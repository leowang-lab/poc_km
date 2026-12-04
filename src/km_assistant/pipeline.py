"""End-to-end pipeline: guardrail -> route -> retrieve -> evidence gate -> draft -> validate -> guardrail."""

from __future__ import annotations

import time
from contextlib import contextmanager

from .config import Settings
from .documents import DocumentIndex
from .generator import Draft, extractive_draft, llm_draft
from .guardrails import Decision as GuardrailDecision
from .guardrails import GuardrailEngine, load_policy
from .graph import GraphError, GraphRetriever
from .llm import JSONLLM, LLMError, make_llm
from .models import AskResult, Decision, DocEvidence, Intent, SQLEvidence
from .router import llm_route, rules_route
from .structured import TemplateRegistry
from .validator import validate

ABSTAIN_HEADER = "I can't answer this reliably from the approved sources."
ABSTAIN_NEXT_STEPS = (
    "Try naming the quarter, product or business unit, or using the policy's own terms. "
    "For anything not covered here, check the source document or contact its owner."
)


class KnowledgeAssistant:
    def __init__(self, settings: Settings | None = None, llm: JSONLLM | None = None):
        self.settings = settings or Settings.from_env()
        self.th = self.settings.thresholds
        self.docs = DocumentIndex(self.settings.docs_db)
        self.registry = TemplateRegistry(self.settings.sql_templates, self.settings.warehouse_db)
        self.guardrails = GuardrailEngine(load_policy(self.settings.guardrail_policy))
        if llm is None and self.settings.llm != "off":
            s = self.settings  # misconfiguration (unknown provider, missing key) raises LLMError here
            llm = make_llm(s.llm, s.model, s.llm_base_url, s.llm_api_key, s.llm_json_mode)
        self.llm = llm
        # Knowledge graph (optional). If it is unavailable, retrieval falls back to keywords and
        # every answer says so; the graph is never a hard dependency.
        self.graph: GraphRetriever | None = None
        self.graph_error: str | None = None
        if self.settings.graph == "lightrag":
            try:
                self.graph = GraphRetriever(self.settings)
            except GraphError as exc:
                self.graph_error = str(exc)

    def close(self) -> None:
        self.docs.close()
        self.registry.close()

    # ------------------------------------------------------------------ main entry point

    def ask(self, question: str) -> AskResult:
        result = AskResult(question=question, decision=Decision.ABSTAIN, answer="")
        question = question.strip()
        if not question:
            return self._abstain(result, ["The question is empty."])

        # 1. Input guardrail: illegal intent, explicit content, personal information.
        with self._timed(result, "input_guardrail"):
            check = self.guardrails.evaluate(question, "input")
        result.guardrails.append(check.to_record())
        if check.decision is not GuardrailDecision.ALLOW:
            return self._finish(result, Decision.BLOCK, check.user_message or "This request can't be processed.")

        # 2. Route by intent.
        with self._timed(result, "route"):
            route = llm_route(question, self.registry, self.llm) if self.llm else rules_route(question, self.registry)
        result.route = route
        if route.intent is Intent.ABSTAIN:
            return self._abstain(result, [route.rationale])

        # 3. Retrieve evidence for the chosen modality.
        gaps: list[str] = []
        if route.intent in (Intent.STRUCTURED, Intent.HYBRID):
            with self._timed(result, "sql"):
                result.sql = self._run_sql(question, route, gaps)
        if route.intent in (Intent.UNSTRUCTURED, Intent.HYBRID):
            with self._timed(result, "retrieve_docs"):
                result.documents = self._retrieve_docs(question, gaps, result.limitations)

        # 4. Evidence gate: no usable evidence means no generation at all.
        doc_ok = bool(result.documents)
        sql_ok = result.sql is not None and result.sql.state == "OK"
        if not doc_ok and not sql_ok:
            return self._abstain(result, gaps)
        partial = False
        if route.intent is Intent.HYBRID and not (doc_ok and sql_ok):
            partial = True
            result.limitations.extend(gaps)

        # 5. Draft claims (extractive, or LLM with extractive fallback).
        with self._timed(result, "draft"):
            draft = self._draft(question, result)
        result.generator = draft.generator
        result.limitations.extend(draft.notes)

        # 6. Groundedness validation.
        with self._timed(result, "validate"):
            report = validate(draft.claims, result.documents, result.sql, self.th)
        result.claims, result.removed_claims = report.kept, report.removed
        if not report.kept:
            reasons = gaps + ["None of the drafted statements could be verified against the retrieved evidence."]
            return self._abstain(result, reasons)
        if report.removed:
            partial = True
            result.limitations.append(
                f"{len(report.removed)} statement(s) were removed because they could not be verified against the evidence."
            )
        if route.intent is Intent.HYBRID and doc_ok and sql_ok:
            cited = report.cited_ids
            if not any(c.startswith("S") for c in cited) or not any(c.startswith("D") for c in cited):
                partial = True
                result.limitations.append("The verified answer uses only one of the two evidence types the question needs.")

        # 7. Output guardrail on every released statement.
        with self._timed(result, "output_guardrail"):
            for claim in result.claims:
                check = self.guardrails.evaluate(claim.text, "output")
                result.guardrails.append(check.to_record())
                if check.decision is GuardrailDecision.BLOCK:
                    return self._finish(result, Decision.BLOCK, check.user_message or "This answer can't be shown.")
                if check.decision is GuardrailDecision.REDACT and check.text is not None:
                    claim.text = check.text
                    partial = True
                    if check.user_message and check.user_message not in result.limitations:
                        result.limitations.append(check.user_message)

        answer = "\n".join(f"- {c.text} [{', '.join(c.citations)}]" for c in result.claims)
        return self._finish(result, Decision.PARTIAL if partial else Decision.ANSWER, answer)

    # ------------------------------------------------------------------ steps

    def _run_sql(self, question: str, route, gaps: list[str]) -> SQLEvidence:
        template = self.registry.templates[route.template_id]
        params, assumptions, errors = self.registry.resolve_params(template, question, route.proposed_params)
        if errors:
            gaps.extend(errors)
            return SQLEvidence(
                id="S1", template_id=template.id, template_version=template.version, title=template.title,
                params=params, state="INVALID_PARAMETER", error="; ".join(errors),
            )
        evidence = self.registry.execute(template, params, self.th.max_sql_rows)
        evidence.assumptions = assumptions
        if evidence.state == "OK":
            return evidence
        gaps.append(
            "The approved SQL template returned no rows for these parameters."
            if evidence.state == "NO_ROWS"
            else "The structured data query failed."
        )
        return evidence

    def _retrieve_docs(self, question: str, gaps: list[str], notes: list[str]) -> list[DocEvidence]:
        candidates = self.docs.search(question, limit=self.th.max_doc_evidence * 2)
        relevant = [d for d in candidates if d.coverage >= self.th.doc_min_coverage][: self.th.max_doc_evidence]
        if self.settings.graph == "lightrag":
            relevant += self._graph_docs(question, relevant, notes)
        for index, doc in enumerate(relevant, start=1):
            doc.id = f"D{index}"
        if not relevant:
            gaps.append("No sufficiently relevant passage was found in the indexed documents.")
        return relevant

    def _graph_docs(self, question: str, keyword_hits: list[DocEvidence], notes: list[str]) -> list[DocEvidence]:
        """Clauses the knowledge graph links to the question. The graph only nominates chunk keys;
        the text comes from the original index and must pass the same relevance gate."""
        if self.graph is None:
            notes.append(f"Knowledge graph unavailable ({self.graph_error}); keyword search only.")
            return []
        try:
            keys = self.graph.search(question, self.th.graph_top_k, self.th.max_doc_evidence * 2)
        except GraphError as exc:
            notes.append(f"Knowledge graph query failed ({exc}); keyword search only.")
            return []
        by_key = {d.chunk_key: d for d in keyword_hits}
        extra: list[DocEvidence] = []
        for doc in self.docs.hydrate(keys, question):
            if doc.chunk_key in by_key:
                by_key[doc.chunk_key].retrieved_by = "bm25+graph"
            elif doc.coverage >= self.th.doc_min_coverage and len(extra) < self.th.max_graph_evidence:
                extra.append(doc)
        return extra

    def _draft(self, question: str, result: AskResult) -> Draft:
        if result.sql is not None and result.sql.state == "OK":
            result.limitations.extend(result.sql.assumptions)
        if self.llm:
            try:
                return llm_draft(question, result.documents, result.sql, self.llm)
            except LLMError as exc:
                result.limitations.append(f"LLM unavailable ({exc}); used the extractive answer instead.")
        return extractive_draft(question, result.documents, result.sql, self.th)

    # ------------------------------------------------------------------ helpers

    def _abstain(self, result: AskResult, reasons: list[str]) -> AskResult:
        why = "\n".join(f"- {r}" for r in dict.fromkeys(reasons) if r)
        text = f"{ABSTAIN_HEADER}\n{why}\n{ABSTAIN_NEXT_STEPS}" if why else f"{ABSTAIN_HEADER}\n{ABSTAIN_NEXT_STEPS}"
        return self._finish(result, Decision.ABSTAIN, text)

    @staticmethod
    def _finish(result: AskResult, decision: Decision, answer: str) -> AskResult:
        result.decision = decision
        result.answer = answer
        result.limitations = list(dict.fromkeys(result.limitations))
        return result

    @staticmethod
    @contextmanager
    def _timed(result: AskResult, stage: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            result.timings_ms[stage] = round((time.perf_counter() - start) * 1000, 2)
