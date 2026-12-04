"""Groundedness validation: every claim must be supported by the evidence it cites.

Checks per claim (all deterministic, no model involved):
  1. CITATION   - it cites at least one id, and every id exists in this request's evidence.
  2. NUMBERS    - every number in the claim appears in the cited evidence (exact match after
                  removing thousands separators). SQL figures must match result fields exactly.
  3. TERMS      - at least `claim_min_support` of the claim's content words (lightly stemmed)
                  appear in the cited evidence.

Unsupported claims are removed, never patched. The pipeline turns the outcome into
ANSWER / PARTIAL / ABSTAIN.

Known limits: term overlap cannot detect a flipped meaning ("must" vs "must not") or a
wrong relationship between correct words. Numbers are the strong check; terms are a
proxy. A model-based entailment check could be added as a further filter that can only
remove claims, never approve one that failed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Thresholds
from .models import Claim, DocEvidence, SQLEvidence
from .text_utils import format_number, numbers, stem_set


@dataclass
class ValidationReport:
    kept: list[Claim] = field(default_factory=list)
    removed: list[Claim] = field(default_factory=list)

    @property
    def cited_ids(self) -> set[str]:
        return {c for claim in self.kept for c in claim.citations}


def validate(claims: list[Claim], docs: list[DocEvidence], sql: SQLEvidence | None, th: Thresholds) -> ValidationReport:
    evidence: dict[str, str] = {d.id: d.support_text() for d in docs}
    if sql is not None and sql.state == "OK":
        evidence[sql.id] = sql.support_text()
    return validate_against(claims, evidence, th)


def validate_against(claims: list[Claim], evidence: dict[str, str], th: Thresholds) -> ValidationReport:
    """Validate claims against evidence texts keyed by id (used by the pipeline and the agent harness)."""
    report = ValidationReport()
    for claim in claims:
        reasons: list[str] = []
        if not claim.citations:
            reasons.append("NO_CITATION")
        unknown = [c for c in claim.citations if c not in evidence]
        if unknown:
            reasons.append(f"UNKNOWN_CITATION:{','.join(unknown)}")

        cited_text = "\n".join(evidence[c] for c in claim.citations if c in evidence)
        if cited_text:
            available = numbers(cited_text)
            missing = sorted(n for n in numbers(claim.text) if n not in available)
            if missing:
                reasons.append(f"NUMBER_NOT_IN_EVIDENCE:{','.join(format_number(n) for n in missing)}")

            claim_terms = stem_set(claim.text)
            if claim_terms:
                claim.support = round(len(claim_terms & stem_set(cited_text)) / len(claim_terms), 3)
                if claim.support < th.claim_min_support:
                    reasons.append(f"LOW_TERM_SUPPORT:{claim.support:.2f}")
            else:
                reasons.append("NO_CONTENT")

        claim.reasons = reasons
        claim.supported = not reasons
        (report.kept if claim.supported else report.removed).append(claim)
    return report
