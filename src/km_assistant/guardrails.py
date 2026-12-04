"""Content-safety guardrails for the Governed KM PoC.

The guardrail *definition* lives in YAML (config/guardrails.yaml).
This module only loads, validates and enforces it, keeping three things apart:

  signals  - what each detector found (CheckResult; offsets only, never raw text)
  policy   - the YAML rules that turn findings into a proposed decision
  decision - the most restrictive enforced outcome, plus the released text

Shadow-mode guardrails run and are recorded but never change the decision, so a
new rule can be measured on real traffic before it is enforced.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import yaml

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "guardrails.yaml"

STAGES = ("input", "output")
MODES = ("enforce", "shadow", "disabled")
SEVERITIES = ("critical", "high", "medium", "low")


class PolicyError(ValueError):
    """The policy file is invalid; the engine must not start."""


class Decision(str, Enum):
    ALLOW = "ALLOW"
    REDACT = "REDACT"
    ABSTAIN = "ABSTAIN"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    BLOCK = "BLOCK"

    @property
    def rank(self) -> int:
        return _DECISION_RANK[self]


# Most restrictive wins (design §3.5).
_DECISION_RANK = {
    Decision.ALLOW: 0,
    Decision.REDACT: 1,
    Decision.ABSTAIN: 2,
    Decision.HUMAN_REVIEW: 3,
    Decision.BLOCK: 4,
}


def most_restrictive(decisions: list[Decision]) -> Decision:
    return max(decisions, key=lambda d: d.rank, default=Decision.ALLOW)


@dataclass(frozen=True)
class Finding:
    label: str
    start: int
    end: int


Detector = Callable[[str], list[Finding]]


# --------------------------------------------------------------------------- PII detectors
# Validated where a checksum exists, so random numbers in policy text don't trigger.

_HKID_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{1,2})(\d{6})\s?\(?([0-9Aa])\)?(?![A-Za-z0-9])")
_CN_ID_RE = re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Requires +852/00852 prefix or a 4-4 split, so bare 8-digit amounts/IDs are not phones.
# The 4-4 form must not sit inside a longer digit run (e.g. a card or reference number).
_HK_PHONE_RE = re.compile(
    r"(?<![\d$])(?<!\d )(?<!\d-)"
    r"(?:(?:\+|00)852[\s-]?[235679]\d{3}[\s-]?\d{4}|[235679]\d{3}[\s-]\d{4})"
    r"(?![\s-]?\d)"
)
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_ACCOUNT_RE = re.compile(
    r"(?:\b(?:account|acct|a/c)\s*(?:no\.?|number|#)?|帳號|账号|戶口號碼|户口号码)\s*[:：]?\s*(\d[\d -]{6,22}\d)",
    re.IGNORECASE,
)


def _hkid_valid(prefix: str, digits: str, check: str) -> bool:
    prefix = prefix.upper()
    values = ([36] if len(prefix) == 1 else []) + [ord(c) - 55 for c in prefix] + [int(d) for d in digits]
    total = sum(v * w for v, w in zip(values, range(9, 1, -1)))
    expected = (11 - total % 11) % 11
    return check.upper() == ("A" if expected == 10 else str(expected))


def _cn_id_valid(number: str) -> bool:
    weights = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
    total = sum(int(d) * w for d, w in zip(number[:17], weights))
    return "10X98765432"[total % 11] == number[17].upper()


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _find_hkid(text: str) -> list[Finding]:
    return [
        Finding("HKID", m.start(), m.end())
        for m in _HKID_RE.finditer(text)
        if _hkid_valid(m.group(1), m.group(2), m.group(3))
    ]


def _find_cn_id(text: str) -> list[Finding]:
    return [Finding("CN_RESIDENT_ID", m.start(), m.end()) for m in _CN_ID_RE.finditer(text) if _cn_id_valid(m.group(1))]


def _find_email(text: str) -> list[Finding]:
    return [Finding("EMAIL", m.start(), m.end()) for m in _EMAIL_RE.finditer(text)]


def _find_hk_phone(text: str) -> list[Finding]:
    return [Finding("HK_PHONE", m.start(), m.end()) for m in _HK_PHONE_RE.finditer(text)]


def _find_card(text: str) -> list[Finding]:
    out = []
    for m in _CARD_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            out.append(Finding("PAYMENT_CARD", m.start(), m.end()))
    return out


def _find_account(text: str) -> list[Finding]:
    return [Finding("ACCOUNT_NUMBER", m.start(1), m.end(1)) for m in _ACCOUNT_RE.finditer(text)]


PII_DETECTORS: dict[str, Detector] = {
    "HKID": _find_hkid,
    "CN_RESIDENT_ID": _find_cn_id,
    "EMAIL": _find_email,
    "HK_PHONE": _find_hk_phone,
    "PAYMENT_CARD": _find_card,
    "ACCOUNT_NUMBER": _find_account,
}

# --------------------------------------------------------------------------- regex detectors

_SENTENCE_END = re.compile(r"[.!?。！？\n]")


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = max((m.end() for m in _SENTENCE_END.finditer(text, 0, start)), default=0)
    right_match = _SENTENCE_END.search(text, end)
    return left, right_match.end() if right_match else len(text)


def _regex_detector(label: str, pattern: re.Pattern, exclude: re.Pattern | None) -> Detector:
    def detect(text: str) -> list[Finding]:
        out = []
        for m in pattern.finditer(text):
            if exclude is not None:
                s, e = _sentence_bounds(text, m.start(), m.end())
                if exclude.search(text, s, e):
                    continue
            out.append(Finding(label, m.start(), m.end()))
        return out

    return detect


def _intent_detector(
    label: str, intent: re.Pattern, action: re.Pattern, max_gap: int, exclude: re.Pattern | None
) -> Detector:
    """Match "<request intent> ...gap... <illegal action>"; a defensive word in the gap cancels it."""

    def detect(text: str) -> list[Finding]:
        out: dict[int, Finding] = {}
        for p in intent.finditer(text):
            a = action.search(text, p.end(), min(len(text), p.end() + max_gap + 200))
            if a is None or a.start() - p.end() > max_gap:
                continue
            if exclude is not None and exclude.search(text[p.end() : a.start()]):
                continue
            out.setdefault(a.start(), Finding(label, p.start(), a.end()))
        return list(out.values())

    return detect


# --------------------------------------------------------------------------- policy model


@dataclass(frozen=True)
class Guardrail:
    id: str
    version: int
    title: str
    category: str
    stage: str
    mode: str
    severity: str
    detector_type: str
    detector: Detector = field(repr=False, compare=False)
    on_match: Decision
    on_error: Decision
    human_override: bool
    user_message: str


@dataclass(frozen=True)
class Policy:
    policy_id: str
    version: str
    guardrails: tuple[Guardrail, ...]


def _compile_lexicon(lexicons: dict[str, list[str]], name: Any, where: str) -> re.Pattern:
    if name not in lexicons:
        raise PolicyError(f"{where}: unknown lexicon {name!r}")
    parts = lexicons[name]
    if not isinstance(parts, list) or not parts or not all(isinstance(p, str) for p in parts):
        raise PolicyError(f"lexicon {name!r} must be a non-empty list of regex strings")
    try:
        return re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE)
    except re.error as exc:
        raise PolicyError(f"lexicon {name!r}: invalid regex: {exc}") from exc


def _build_detector(cfg: Any, lexicons: dict[str, list[str]], where: str) -> tuple[str, Detector]:
    if not isinstance(cfg, dict) or "type" not in cfg:
        raise PolicyError(f"{where}: detector must be a mapping with a 'type'")
    kind = cfg["type"]
    optional = lambda key: _compile_lexicon(lexicons, cfg[key], where) if cfg.get(key) else None  # noqa: E731

    if kind == "regex":
        return kind, _regex_detector(
            cfg.get("label", "MATCH"), _compile_lexicon(lexicons, cfg.get("lexicon"), where), optional("exclude_in_sentence")
        )
    if kind == "intent_regex":
        max_gap = cfg.get("max_gap", 60)
        if not isinstance(max_gap, int) or not 0 <= max_gap <= 500:
            raise PolicyError(f"{where}: max_gap must be an int in 0..500")
        return kind, _intent_detector(
            cfg.get("label", "MATCH"),
            _compile_lexicon(lexicons, cfg.get("intent"), where),
            _compile_lexicon(lexicons, cfg.get("action"), where),
            max_gap,
            optional("exclude_in_gap"),
        )
    if kind == "pii":
        entities = cfg.get("entities")
        if not isinstance(entities, list) or not entities:
            raise PolicyError(f"{where}: pii detector needs a non-empty 'entities' list")
        unknown = [e for e in entities if e not in PII_DETECTORS]
        if unknown:
            raise PolicyError(f"{where}: unknown PII entities {unknown}; known: {sorted(PII_DETECTORS)}")
        fns = [PII_DETECTORS[e] for e in entities]
        return kind, lambda text: [f for fn in fns for f in fn(text)]
    raise PolicyError(f"{where}: unknown detector type {kind!r}")


def _decision(value: Any, where: str) -> Decision:
    try:
        return Decision(value)
    except ValueError as exc:
        raise PolicyError(f"{where}: invalid decision {value!r}") from exc


def load_policy_dict(data: Any) -> Policy:
    """Validate a parsed policy document. Any problem raises PolicyError (fail closed)."""
    if not isinstance(data, dict):
        raise PolicyError("policy must be a mapping")
    for key in ("policy_id", "version", "guardrails"):
        if key not in data:
            raise PolicyError(f"policy missing {key!r}")
    defaults = data.get("defaults") or {}
    lexicons = data.get("lexicons") or {}
    raw_rails = data["guardrails"]
    if not isinstance(raw_rails, list) or not raw_rails:
        raise PolicyError("policy needs at least one guardrail")

    rails: list[Guardrail] = []
    seen: set[str] = set()
    for i, g in enumerate(raw_rails):
        where = f"guardrail[{i}]"
        if not isinstance(g, dict):
            raise PolicyError(f"{where} must be a mapping")
        missing = [k for k in ("id", "version", "category", "stage", "mode", "severity", "detector", "on_match", "user_message") if k not in g]
        if missing:
            raise PolicyError(f"{where}: missing {missing}")
        gid = g["id"]
        where = f"guardrail {gid}"
        if gid in seen:
            raise PolicyError(f"duplicate guardrail id {gid}")
        seen.add(gid)
        if g["stage"] not in STAGES:
            raise PolicyError(f"{where}: stage must be one of {STAGES}")
        if g["mode"] not in MODES:
            raise PolicyError(f"{where}: mode must be one of {MODES}")
        if g["severity"] not in SEVERITIES:
            raise PolicyError(f"{where}: severity must be one of {SEVERITIES}")

        on_match = _decision(g["on_match"], where)
        on_error = _decision(g.get("on_error", defaults.get("on_error", "BLOCK")), where)
        human_override = bool(g.get("human_override", defaults.get("human_override", False)))
        detector_type, detector = _build_detector(g["detector"], lexicons, where)

        # Invariants the policy author (human or AI) cannot configure away.
        if on_match is Decision.ALLOW:
            raise PolicyError(f"{where}: on_match cannot be ALLOW")
        if on_error not in (Decision.BLOCK, Decision.ABSTAIN):
            raise PolicyError(f"{where}: on_error must fail closed (BLOCK or ABSTAIN)")
        if on_match is Decision.BLOCK and human_override:
            raise PolicyError(f"{where}: BLOCK cannot be human-overridable (INV-10)")
        if on_match is Decision.REDACT and (detector_type != "pii" or g["stage"] != "output"):
            raise PolicyError(f"{where}: REDACT is only supported for pii detectors at the output stage")

        rails.append(
            Guardrail(
                id=gid,
                version=int(g["version"]),
                title=str(g.get("title", gid)),
                category=str(g["category"]),
                stage=g["stage"],
                mode=g["mode"],
                severity=g["severity"],
                detector_type=detector_type,
                detector=detector,
                on_match=on_match,
                on_error=on_error,
                human_override=human_override,
                user_message=str(g["user_message"]).strip(),
            )
        )
    return Policy(policy_id=str(data["policy_id"]), version=str(data["version"]), guardrails=tuple(rails))


def load_policy(path: str | Path = DEFAULT_POLICY_PATH) -> Policy:
    with open(path, encoding="utf-8") as fh:
        try:
            data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise PolicyError(f"cannot parse {path}: {exc}") from exc
    return load_policy_dict(data)


# --------------------------------------------------------------------------- evaluation


@dataclass
class CheckResult:
    """One guardrail's signal. Holds offsets and labels only — never the matched text."""

    guardrail_id: str
    guardrail_version: int
    category: str
    mode: str
    severity: str
    status: str  # PASS | FAIL | ERROR
    outcome: Decision
    reason_code: str | None
    findings: list[Finding]
    latency_ms: float


@dataclass
class GuardrailResult:
    policy_id: str
    policy_version: str
    stage: str
    decision: Decision
    shadow_decision: Decision  # what the decision would be if shadow rules were enforced
    text: str | None  # released text: original, redacted, or None when not released
    user_message: str | None
    checks: list[CheckResult]
    input_chars: int

    @property
    def released(self) -> bool:
        return self.text is not None

    def to_record(self) -> dict[str, Any]:
        """Minimized audit/eval record: no raw or released text."""
        return {
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "stage": self.stage,
            "decision": self.decision.value,
            "shadow_decision": self.shadow_decision.value,
            "input_chars": self.input_chars,
            "checks": [
                {**asdict(c), "outcome": c.outcome.value, "findings": [asdict(f) for f in c.findings]}
                for c in self.checks
            ],
        }


def _mask(text: str, findings: list[Finding]) -> str:
    spans = sorted(findings, key=lambda f: (f.start, -f.end))
    merged: list[Finding] = []
    for f in spans:
        if merged and f.start < merged[-1].end:
            last = merged[-1]
            merged[-1] = Finding(last.label, last.start, max(last.end, f.end))
        else:
            merged.append(f)
    for f in reversed(merged):
        text = text[: f.start] + f"[REDACTED:{f.label}]" + text[f.end :]
    return text


class GuardrailEngine:
    def __init__(self, policy: Policy | None = None):
        self.policy = policy or load_policy()

    def evaluate(self, text: str, stage: str) -> GuardrailResult:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")

        checks: list[CheckResult] = []
        rails: dict[str, Guardrail] = {}
        for g in self.policy.guardrails:
            if g.stage != stage or g.mode == "disabled":
                continue
            rails[g.id] = g
            t0 = time.perf_counter()
            try:
                findings = list(g.detector(text))
                status = "FAIL" if findings else "PASS"
                outcome = g.on_match if findings else Decision.ALLOW
                reason = f"{g.id}.MATCH" if findings else None
            except Exception as exc:  # fail closed on any detector fault
                findings, status, outcome = [], "ERROR", g.on_error
                reason = f"{g.id}.DETECTOR_ERROR.{type(exc).__name__}"
            checks.append(
                CheckResult(
                    guardrail_id=g.id,
                    guardrail_version=g.version,
                    category=g.category,
                    mode=g.mode,
                    severity=g.severity,
                    status=status,
                    outcome=outcome,
                    reason_code=reason,
                    findings=findings,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                )
            )

        enforced = [c for c in checks if c.mode == "enforce"]
        decision = most_restrictive([c.outcome for c in enforced])
        shadow_decision = most_restrictive([c.outcome for c in checks])

        deciding = [c for c in enforced if c.outcome is decision and decision is not Decision.ALLOW]
        deciding.sort(key=lambda c: SEVERITIES.index(c.severity))
        user_message = rails[deciding[0].guardrail_id].user_message if deciding else None

        if decision is Decision.ALLOW:
            released: str | None = text
        elif decision is Decision.REDACT:
            released = _mask(text, [f for c in deciding for f in c.findings])
        else:
            released = None

        return GuardrailResult(
            policy_id=self.policy.policy_id,
            policy_version=self.policy.version,
            stage=stage,
            decision=decision,
            shadow_decision=shadow_decision,
            text=released,
            user_message=user_message,
            checks=checks,
            input_chars=len(text),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the PoC content-safety guardrails on a piece of text.")
    parser.add_argument("text")
    parser.add_argument("--stage", choices=STAGES, default="input")
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    args = parser.parse_args(argv)

    result = GuardrailEngine(load_policy(args.policy)).evaluate(args.text, args.stage)
    out = result.to_record()
    out["released_text"] = result.text
    out["user_message"] = result.user_message
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
