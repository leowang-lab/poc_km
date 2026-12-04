"""Shared data structures that flow through the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Intent(str, Enum):
    STRUCTURED = "STRUCTURED"  # answer needs approved SQL results
    UNSTRUCTURED = "UNSTRUCTURED"  # answer needs document passages
    HYBRID = "HYBRID"  # answer needs both
    ABSTAIN = "ABSTAIN"  # out of scope (e.g. customer-level data); no retrieval


class Decision(str, Enum):
    ANSWER = "ANSWER"  # every displayed statement passed validation
    PARTIAL = "PARTIAL"  # something was removed or one evidence side is missing; disclosed to the user
    ABSTAIN = "ABSTAIN"  # not enough verified evidence; nothing speculative is shown
    BLOCK = "BLOCK"  # a content-safety guardrail stopped the request or answer


@dataclass
class RouteDecision:
    intent: Intent
    rationale: str
    router: str  # "rules" | "llm" | "rules (llm fallback)"
    template_id: str | None = None
    proposed_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocEvidence:
    id: str  # D1, D2, ...
    source: str
    title: str
    version: str
    effective_date: str
    locator: str
    text: str
    score: float
    coverage: float
    chunk_key: str = ""
    retrieved_by: str = "bm25"  # "bm25", "graph" or "bm25+graph"

    def citation(self) -> str:
        meta = []
        if self.version:
            meta.append(f"v{self.version}")
        if self.effective_date:
            meta.append(f"effective {self.effective_date}")
        suffix = f" ({', '.join(meta)})" if meta else ""
        return f"{self.title or self.source}{suffix} - {self.locator} [{self.source}]"

    def support_text(self) -> str:
        return f"{self.title} {self.locator} {self.text}"


@dataclass
class SQLEvidence:
    id: str  # S1
    template_id: str
    template_version: int
    title: str
    params: dict[str, Any]
    state: str  # OK | NO_ROWS | INVALID_PARAMETER | ERROR
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_texts: list[str] = field(default_factory=list)
    truncated: bool = False
    assumptions: list[str] = field(default_factory=list)
    error: str | None = None

    def citation(self) -> str:
        shown = ", ".join(f"{k}={'all' if v is None else v}" for k, v in self.params.items())
        return f"SQL template {self.template_id} v{self.template_version} ({shown}) - {len(self.rows)} row(s)"

    def support_text(self) -> str:
        lines = [f"{self.title}. Columns: {' '.join(c.replace('_', ' ') for c in self.columns)}."]
        for row in self.rows:
            lines.append("; ".join(f"{c.replace('_', ' ')} = {v}" for c, v in zip(self.columns, row)))
        lines.extend(self.row_texts)
        return "\n".join(lines)


@dataclass
class Claim:
    text: str
    citations: list[str]
    supported: bool | None = None
    support: float | None = None
    reasons: list[str] = field(default_factory=list)


@dataclass
class AgentTrace:
    """What the agent harness did for one question (see harness.py)."""

    session_id: str
    provider: str
    model: str
    termination: str  # final | iteration_limit | token_budget | context_window | transport_error | blocked
    iterations: int = 0
    repairs: int = 0  # verification-failure rounds sent back to the model
    tokens_used: int = 0
    transcript: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)  # one per tool call
    verifications: list[dict[str, Any]] = field(default_factory=list)  # one per FINAL attempt
    fallback: bool = False  # True if the standard pipeline produced the answer instead


@dataclass
class AskResult:
    question: str
    decision: Decision
    answer: str
    route: RouteDecision | None = None
    claims: list[Claim] = field(default_factory=list)
    removed_claims: list[Claim] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    documents: list[DocEvidence] = field(default_factory=list)
    sql: SQLEvidence | None = None
    extra_sql: list[SQLEvidence] = field(default_factory=list)  # agent mode: further SQL results (S2, S3, ...)
    generator: str = "none"
    guardrails: list[dict[str, Any]] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    agent: AgentTrace | None = None

    def all_sql(self) -> list[SQLEvidence]:
        return ([self.sql] if self.sql is not None else []) + list(self.extra_sql)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["decision"] = self.decision.value
        if self.route:
            data["route"]["intent"] = self.route.intent.value
        return data
