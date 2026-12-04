"""LLM provider layer: OpenAI-compatible client (OpenAI, Kimi), provider factory, schema checks."""

from __future__ import annotations

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest import mock

from _support import built_settings

from km_assistant.config import Settings
from km_assistant.llm import PROVIDERS, LLMError, OpenAICompatibleJSON, make_llm, schema_errors
from km_assistant.models import Decision
from km_assistant.pipeline import KnowledgeAssistant

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["STRUCTURED", "UNSTRUCTURED"]},
        "ids": {"type": "array", "items": {"type": "string", "enum": ["D1", "S1"]}},
        "done": {"type": "boolean"},
    },
    "required": ["intent", "ids", "done"],
    "additionalProperties": False,
}
GOOD = {"intent": "STRUCTURED", "ids": ["D1"], "done": True}


def completion(content=json.dumps(GOOD), finish_reason="stop", refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason, message=message)])


class StubOpenAI:
    def __init__(self, response):
        self.sent: dict = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.response = response

    def _create(self, **kwargs):
        self.sent = kwargs
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class OpenAICompatibleTests(unittest.TestCase):
    def test_strict_json_schema_request(self):
        stub = StubOpenAI(completion())
        llm = OpenAICompatibleJSON("kimi-k2.6", client=stub, provider="kimi")
        self.assertEqual(llm.complete("sys", "user", SCHEMA), GOOD)
        self.assertEqual(stub.sent["model"], "kimi-k2.6")
        self.assertEqual(stub.sent["messages"][0], {"role": "system", "content": "sys"})
        fmt = stub.sent["response_format"]
        self.assertEqual((fmt["type"], fmt["json_schema"]["strict"]), ("json_schema", True))
        self.assertEqual(fmt["json_schema"]["schema"], SCHEMA)
        self.assertNotIn("reasoning_effort", stub.sent)

    def test_json_object_mode_puts_schema_in_prompt(self):
        stub = StubOpenAI(completion("```json\n" + json.dumps(GOOD) + "\n```"))
        llm = OpenAICompatibleJSON("m", client=stub, json_mode="json_object")
        self.assertEqual(llm.complete("sys", "user", SCHEMA), GOOD)
        self.assertEqual(stub.sent["response_format"], {"type": "json_object"})
        self.assertIn('"additionalProperties": false', stub.sent["messages"][0]["content"])

    def test_failures_raise_llm_error(self):
        cases = {
            "truncated": completion(finish_reason="length"),
            "filtered": completion(finish_reason="content_filter"),
            "refusal": completion(content=None, refusal="I can't help with that."),
            "empty": completion(content=""),
            "not json": completion(content="sure! here you go"),
            "schema": completion(content=json.dumps({**GOOD, "intent": "SOMETHING"})),
            "extra key": completion(content=json.dumps({**GOOD, "note": "x"})),
            "network": RuntimeError("connection reset"),
        }
        for name, response in cases.items():
            with self.subTest(name), self.assertRaises(LLMError):
                OpenAICompatibleJSON("m", client=StubOpenAI(response)).complete("s", "u", SCHEMA)


class SchemaCheckTests(unittest.TestCase):
    def test_reports_type_enum_required_and_extra_keys(self):
        self.assertEqual(schema_errors(GOOD, SCHEMA), [])
        errors = schema_errors({"intent": 3, "ids": ["D9"], "x": 1}, SCHEMA)
        joined = " ".join(errors)
        for fragment in ("$.intent: expected string", "$.ids[0]: 'D9' not in enum", "$.done: missing", "$.x: not allowed"):
            self.assertIn(fragment, joined)
        self.assertEqual(schema_errors({"done": 1}, {"properties": {"done": {"type": "boolean"}}}), ["$.done: expected boolean"])


class ProviderFactoryTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(PROVIDERS["kimi"][:2], ("https://api.moonshot.ai/v1", "MOONSHOT_API_KEY"))
        self.assertEqual(PROVIDERS["openai"][1], "OPENAI_API_KEY")

    def test_missing_key_is_a_clear_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(LLMError, "MOONSHOT_API_KEY"):
                make_llm("kimi")
        with self.assertRaisesRegex(LLMError, "unknown LLM provider"):
            make_llm("gemini")

    def test_settings_read_provider_env(self):
        env = {"KM_LLM": "kimi", "KM_LLM_BASE_URL": "https://api.moonshot.cn/v1", "KM_LLM_JSON_MODE": "json_object"}
        with mock.patch.dict(os.environ, env, clear=True):
            s = Settings.from_env()
        self.assertEqual((s.llm, s.model, s.llm_base_url, s.llm_json_mode), ("kimi", None, "https://api.moonshot.cn/v1", "json_object"))
        with mock.patch.dict(os.environ, {"KM_LLM": "gemini"}, clear=True), self.assertRaises(ValueError):
            Settings.from_env()


@unittest.skipUnless(__import__("importlib").util.find_spec("openai"), "openai package not installed")
class RealSDKWireTests(unittest.TestCase):
    """Runs the real `openai` SDK against a local fake OpenAI-compatible server, so the request
    body and response parsing are exercised end to end without a key or network access."""

    def setUp(self):
        self.requests: list[dict] = []
        self.replies: list[dict] = []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                payload = json.dumps({
                    "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": json.dumps(test.replies.pop(0))}}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_kimi_preset_through_the_real_sdk_and_pipeline(self):
        route = {"intent": "UNSTRUCTURED", "sql_template": "NONE", "quarter": "", "rationale": "policy question",
                 "business_unit": "", "product": "", "risk_rating": ""}
        draft = {"claims": [{"text": "Cash transactions of HK$120,000 or more must be reported.", "citations": ["D1"]}],
                 "insufficient_evidence": False, "missing": ""}
        self.replies = [route, draft]
        llm = make_llm("kimi", base_url=self.base_url, api_key="sk-test")
        assistant = KnowledgeAssistant(built_settings(), llm=llm)
        try:
            result = assistant.ask("What is the cash transaction reporting threshold?")
        finally:
            assistant.close()

        self.assertEqual(len(self.requests), 2)
        first = self.requests[0]
        self.assertEqual((first["path"], first["auth"]), ("/v1/chat/completions", "Bearer sk-test"))
        self.assertEqual(first["body"]["model"], PROVIDERS["kimi"][2])
        self.assertEqual(first["body"]["response_format"]["type"], "json_schema")
        self.assertEqual((result.route.router, result.generator), ("llm", "llm"))
        self.assertIn(result.decision, (Decision.ANSWER, Decision.PARTIAL))
        self.assertTrue(result.claims and all(c.supported for c in result.claims))


if __name__ == "__main__":
    unittest.main()
