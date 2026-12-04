"""Optional LLM clients used for routing and answer drafting.

Providers (KM_LLM):
- anthropic: Claude via the Anthropic Messages API with structured outputs.
- openai:    OpenAI Chat Completions, or any OpenAI-compatible endpoint via KM_LLM_BASE_URL.
- kimi:      Moonshot Kimi, which speaks the OpenAI Chat Completions protocol.

Every client exposes the same call: complete(system, user, schema, effort) -> dict.
The LLM only *proposes*: a route, or a draft answer as JSON claims. The returned JSON is
checked against the schema here, and deterministic code downstream validates every
proposal, so a wrong or failed call degrades to the rules router or the extractive answer
instead of releasing unchecked text.
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol


class LLMError(RuntimeError):
    pass


class JSONLLM(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict[str, Any], effort: str = "medium") -> dict[str, Any]: ...

    def text(self, system: str | None, messages: list[dict[str, str]]) -> str: ...


# --------------------------------------------------------------------------- providers

# name -> (default base URL, API key env var, default model). KM_LLM_BASE_URL, KM_LLM_API_KEY
# and KM_MODEL override these. Model names change often: check your provider's model list.
PROVIDERS: dict[str, tuple[str | None, str, str]] = {
    "anthropic": (None, "ANTHROPIC_API_KEY", "claude-opus-5-5"),
    "openai": (None, "OPENAI_API_KEY", "gpt-5"),
    # International platform. Mainland-China accounts: KM_LLM_BASE_URL=https://api.moonshot.cn/v1
    "kimi": ("https://api.moonshot.ai/v1", "MOONSHOT_API_KEY", "kimi-k2.6"),
}


def make_llm(provider: str, model: str | None = None, base_url: str | None = None,
             api_key: str | None = None, json_mode: str = "json_schema") -> JSONLLM:
    """Build the client for a provider. Raises LLMError if it cannot be configured."""
    if provider not in PROVIDERS:
        raise LLMError(f"unknown LLM provider {provider!r}; expected one of {', '.join(PROVIDERS)}")
    default_url, key_env, default_model = PROVIDERS[provider]
    model = model or default_model
    if provider == "anthropic":
        return ClaudeJSON(model, api_key=api_key)
    key = api_key or os.environ.get(key_env)
    if not key:
        raise LLMError(f"KM_LLM={provider} needs {key_env} (or KM_LLM_API_KEY) to be set")
    return OpenAICompatibleJSON(model, base_url=base_url or default_url, api_key=key, json_mode=json_mode, provider=provider)


class ClaudeJSON:
    """Single-call JSON helper on top of the Anthropic Messages API with structured outputs."""

    def __init__(self, model: str, client: Any | None = None, api_key: str | None = None):
        self.model = model
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise LLMError("KM_LLM=anthropic needs the 'anthropic' package: pip install -e '.[anthropic]'") from exc
            # Without an explicit key the SDK reads ANTHROPIC_API_KEY (or an `ant auth login` profile).
            client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.client = client

    def complete(self, system: str, user: str, schema: dict[str, Any], effort: str = "medium") -> dict[str, Any]:
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
                # If the model declines on a safety classifier, the API retries on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except Exception as exc:  # network, auth, rate limit, bad request: caller falls back to rules
            raise LLMError(f"{type(exc).__name__}: {getattr(exc, 'message', exc)}") from exc

        if response.stop_reason == "refusal":
            raise LLMError("model declined the request")
        if response.stop_reason == "max_tokens":
            raise LLMError("response truncated at max_tokens")
        text = next((block.text for block in response.content if getattr(block, "type", "") == "text"), None)
        if not text:
            raise LLMError("no text block in response")
        return parse_json_object(text, schema)

    def text(self, system: str | None, messages: list[dict[str, str]]) -> str:
        """Free-text completion (used by the LightRAG extraction stage, whose prompts define
        their own output format)."""
        kwargs: dict[str, Any] = {"system": system} if system else {}
        try:
            response = self.client.messages.create(model=self.model, max_tokens=16000, messages=messages, **kwargs)
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {getattr(exc, 'message', exc)}") from exc
        if response.stop_reason in ("refusal", "max_tokens"):
            raise LLMError(f"stop_reason={response.stop_reason}")
        return "".join(block.text for block in response.content if getattr(block, "type", "") == "text")


class OpenAICompatibleJSON:
    """Single-call JSON helper on top of the OpenAI Chat Completions protocol.

    Works with OpenAI, Kimi (Moonshot) and other OpenAI-compatible servers.
    json_mode="json_schema" asks the server to enforce the schema (strict structured output);
    json_mode="json_object" is for servers that only support JSON mode: the schema goes into
    the system prompt instead. In both modes the reply is checked against the schema locally.
    """

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 json_mode: str = "json_schema", provider: str = "openai", client: Any | None = None):
        if json_mode not in ("json_schema", "json_object"):
            raise LLMError("KM_LLM_JSON_MODE must be 'json_schema' or 'json_object'")
        self.model = model
        self.json_mode = json_mode
        self.provider = provider
        if client is None:
            try:
                import openai
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise LLMError(f"KM_LLM={provider} needs the 'openai' package: pip install -e '.[openai]'") from exc
            client = openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=2, timeout=120)
        self.client = client

    def complete(self, system: str, user: str, schema: dict[str, Any], effort: str = "medium") -> dict[str, Any]:
        # `effort` is not sent: reasoning-effort values differ between providers and models,
        # and non-reasoning models reject the parameter. Provider defaults are used instead.
        if self.json_mode == "json_schema":
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {"name": "km_response", "strict": True, "schema": schema},
            }
        else:
            response_format = {"type": "json_object"}
            system = (f"{system}\n\nReply with a single JSON object (no prose, no code fences) that matches "
                      f"this JSON Schema:\n{json.dumps(schema)}")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format=response_format,
            )
        except Exception as exc:  # network, auth, rate limit, bad request: caller falls back to rules
            raise LLMError(f"{type(exc).__name__}: {getattr(exc, 'message', exc)}") from exc

        if not getattr(response, "choices", None):
            raise LLMError("no choices in response")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("response truncated (finish_reason=length)")
        if choice.finish_reason == "content_filter":
            raise LLMError("response blocked by the provider's content filter")
        message = choice.message
        if getattr(message, "refusal", None):
            raise LLMError("model declined the request")
        if not message.content:
            raise LLMError("empty message content")
        return parse_json_object(message.content, schema)

    def text(self, system: str | None, messages: list[dict[str, str]]) -> str:
        """Free-text completion (used by the LightRAG extraction stage)."""
        full = ([{"role": "system", "content": system}] if system else []) + messages
        try:
            response = self.client.chat.completions.create(model=self.model, messages=full)
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {getattr(exc, 'message', exc)}") from exc
        if not getattr(response, "choices", None):
            raise LLMError("no choices in response")
        choice = response.choices[0]
        if choice.finish_reason in ("length", "content_filter") or getattr(choice.message, "refusal", None):
            raise LLMError(f"finish_reason={choice.finish_reason}")
        return choice.message.content or ""


# --------------------------------------------------------------------------- JSON checks

def parse_json_object(text: str, schema: dict[str, Any]) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):  # tolerate a fenced reply from servers without strict JSON output
        text = text.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError("response was not valid JSON") from exc
    if not isinstance(data, dict):
        raise LLMError("response JSON was not an object")
    problems = schema_errors(data, schema)
    if problems:
        raise LLMError("response did not match the schema: " + "; ".join(problems[:3]))
    return data


_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}


def schema_errors(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Check the JSON Schema subset this project uses: type, enum, properties, required,
    additionalProperties=false, items. Servers enforce the schema in strict mode; this keeps
    servers that only promise JSON (or ignore response_format) on the same contract."""
    errors: list[str] = []
    expected = schema.get("type")
    if expected in _TYPES:
        ok = isinstance(value, _TYPES[expected]) and not (expected in ("integer", "number") and isinstance(value, bool))
        if not ok:
            return [f"{path}: expected {expected}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        errors += [f"{path}.{k}: missing" for k in schema.get("required", []) if k not in value]
        if schema.get("additionalProperties") is False:
            errors += [f"{path}.{k}: not allowed" for k in value if k not in props]
        for k, sub in props.items():
            if k in value:
                errors += schema_errors(value[k], sub, f"{path}.{k}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors += schema_errors(item, schema["items"], f"{path}[{i}]")
    return errors
