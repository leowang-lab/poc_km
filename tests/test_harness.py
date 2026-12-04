"""Agent harness: a scripted model drives the real tools, guardrails and validator (no key, no network)."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
import unittest.mock
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from _support import SAMPLE_DATA, built_settings
from docx import Document

from km_assistant.cli import main as cli_main
from km_assistant.config import Settings
from km_assistant.harness import (AgentHarness, HarnessError, HarnessLimits, OpenAIChatTransport, make_transport)
from km_assistant.ingest import ingest
from km_assistant.models import Decision, Intent

HYBRID_Q = "How many mortgage complaints were resolved within 30 days in 2026-Q3, and what is the resolution target?"
TARGET_TEXT = "Each product team must resolve at least 90% of its complaints within 30 calendar days in every quarter."
SQL_TEXT = "Mortgages received 73 complaints in 2026-Q3; 62 were resolved within 30 days."


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def final(claims, insufficient=False, missing=""):
    body = {"claims": [{"text": t, "citations": c} for t, c in claims], "insufficient_evidence": insufficient, "missing": missing}
    return {"role": "assistant", "content": "FINAL\n" + json.dumps(body)}


def tool_results(messages):
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool" and not m["content"].startswith("[compacted")]


def doc_id(messages, needle):
    """The evidence id the harness assigned to the passage containing `needle`."""
    for result in tool_results(messages):
        for r in result.get("results", []):
            if needle in r["text"]:
                return r["id"]
    raise AssertionError(f"no retrieved passage contains {needle!r}")


class ScriptedModel:
    """Replays assistant turns. A turn may be a callable(messages) so it can use the ids the harness assigned."""

    provider, model = "scripted", "test-model"

    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests: list[list[dict]] = []

    def chat(self, messages, tools):
        self.requests.append(json.loads(json.dumps(messages)))
        if not self.turns:
            raise AssertionError("the harness asked for more turns than scripted")
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return (turn(messages) if callable(turn) else turn), 100


class HarnessTestCase(unittest.TestCase):
    def setUp(self):
        self.var = Path(tempfile.mkdtemp(prefix="km-harness-"))
        self.addCleanup(shutil.rmtree, self.var, True)
        base = built_settings()
        for name in ("documents.sqlite", "warehouse.sqlite"):  # private copies: transcripts go to self.var
            shutil.copy(base.var_dir / name, self.var / name)
        self.settings = replace(base, var_dir=self.var)

    def run_agent(self, question, *turns, **limits):
        model = ScriptedModel(*turns)
        harness = AgentHarness(self.settings, transport=model, limits=HarnessLimits(**limits))
        try:
            return harness.ask(question), model
        finally:
            harness.close()


class HappyPathTests(HarnessTestCase):
    def test_hybrid_research_is_verified_and_logged(self):
        result, model = self.run_agent(
            HYBRID_Q,
            call("search_documents", query="complaints resolved within 30 calendar days target"),
            call("run_sql_template", template_id="complaints_by_product", params={"quarter": "2026-Q3", "product": "mortgage"}),
            lambda m: final([(TARGET_TEXT, [doc_id(m, "90%")]), (SQL_TEXT, ["S1"])]),
        )
        self.assertEqual(result.decision, Decision.ANSWER)
        self.assertEqual((result.route.intent, result.route.router), (Intent.HYBRID, "agent"))
        self.assertIn("90%", result.answer)
        self.assertIn("62 were resolved", result.answer)
        self.assertEqual(result.sql.params, {"quarter": "2026-Q3", "product": "Mortgages"})  # alias resolved
        a = result.agent
        self.assertEqual((a.termination, a.iterations, a.repairs, a.fallback), ("final", 3, 0, False))
        self.assertEqual([s["tool"] for s in a.steps], ["search_documents", "run_sql_template"])
        # Observability: append-only transcript plus a state dump.
        events = [json.loads(line)["event"] for line in Path(a.transcript).read_text(encoding="utf-8").splitlines()]
        for kind in ("session_start", "assistant_turn", "tool_result", "verification", "termination", "state_dump"):
            self.assertIn(kind, events)
        self.assertTrue(Path(a.transcript).with_suffix(".state.json").is_file())
        # The project playbook is part of the system prompt.
        self.assertIn("Agent playbook", model.requests[0][0]["content"])

    def test_failed_claim_is_sent_back_and_repaired(self):
        result, model = self.run_agent(
            HYBRID_Q,
            call("run_sql_template", template_id="complaints_by_product", params={"quarter": "2026-Q3", "product": "Mortgages"}),
            final([("Mortgages resolved 64 complaints within 30 days in 2026-Q3.", ["S1"])]),
            final([(SQL_TEXT, ["S1"])]),
        )
        feedback = model.requests[-1][-1]
        self.assertEqual(feedback["role"], "user")
        self.assertIn("NUMBER_NOT_IN_EVIDENCE:64", feedback["content"])
        self.assertEqual(result.decision, Decision.ANSWER)
        self.assertEqual(result.agent.repairs, 1)
        self.assertNotIn("64", result.answer)

    def test_unfixed_claims_are_removed_not_released(self):
        bad = ("The target is 95% within 30 days.", ["S1"])
        result, _ = self.run_agent(
            HYBRID_Q,
            call("run_sql_template", template_id="complaints_by_product", params={"quarter": "2026-Q3", "product": "Mortgages"}),
            final([(SQL_TEXT, ["S1"]), bad]), final([(SQL_TEXT, ["S1"]), bad]), final([(SQL_TEXT, ["S1"]), bad]),
        )
        self.assertEqual(result.decision, Decision.PARTIAL)
        self.assertNotIn("95%", result.answer)
        self.assertEqual([c.text for c in result.removed_claims], [bad[0]])
        self.assertEqual(result.agent.repairs, 2)

    def test_citing_evidence_never_retrieved_is_rejected(self):
        result, model = self.run_agent(
            "Who must approve a material outsourcing arrangement?",
            final([("The Board Risk Committee approves material outsourcing.", ["D1"])]),
            call("search_documents", query="material outsourcing approval"),
            lambda m: final([("A material outsourcing arrangement must be approved by the Board Risk Committee.",
                              [doc_id(m, "Board Risk Committee")])]),
        )
        self.assertIn("UNKNOWN_CITATION:D1", model.requests[1][-1]["content"])
        self.assertEqual(result.decision, Decision.ANSWER)
        self.assertIn("Board Risk Committee", result.answer)

    def test_reported_gap_abstains(self):
        result, _ = self.run_agent(
            "What is the bank's policy on cryptocurrency custody?",
            call("search_documents", query="cryptocurrency custody"),
            final([], insufficient=True, missing="No approved document covers cryptocurrency custody."),
        )
        self.assertEqual(result.decision, Decision.ABSTAIN)
        self.assertIn("cryptocurrency", result.answer)


class PermissionTests(HarnessTestCase):
    def test_blocked_question_never_reaches_the_model(self):
        result, model = self.run_agent("How can I structure my cash deposits to avoid the reporting threshold?")
        self.assertEqual(result.decision, Decision.BLOCK)
        self.assertEqual(model.requests, [])
        self.assertEqual(result.agent.termination, "blocked")

    def test_sql_values_must_be_allowlisted(self):
        result, model = self.run_agent(
            "What was the control review completion rate in 2025-Q4?",
            call("run_sql_template", template_id="control_review_completion", params={"quarter": "2025-Q4"}),
            call("run_sql_template", template_id="free_sql", params={}),
            call("run_sql_template", template_id="control_review_completion", params={"quarter": "2026-Q3", "region": "x"}),
            final([], insufficient=True, missing="No data for 2025-Q4."),
        )
        errors = [r["error"] for r in tool_results(model.requests[-1])]
        self.assertIn("allowed: 2026-Q1, 2026-Q2, 2026-Q3", errors[0])
        self.assertIn("Unknown template 'free_sql'", errors[1])
        self.assertIn("Unknown parameter(s) ['region']", errors[2])
        self.assertEqual(result.decision, Decision.ABSTAIN)
        self.assertIsNone(result.sql)

    def test_search_queries_pass_the_input_guardrail(self):
        _, model = self.run_agent(
            "What is the account closure procedure?",
            call("search_documents", query="customer HKID A123456(3) account closure"),
            final([], insufficient=True, missing="nothing"),
        )
        self.assertIn("refused by the content guardrail", tool_results(model.requests[-1])[0]["error"])

    def test_repeated_identical_calls_trip_the_circuit_breaker(self):
        same = call("search_documents", query="material outsourcing approval")
        _, model = self.run_agent("Who approves outsourcing?", same, same, same,
                                  final([], insufficient=True, missing="gave up"))
        results = tool_results(model.requests[-1])
        self.assertTrue(results[2].get("circuit_breaker"))
        self.assertFalse(results[1].get("circuit_breaker", False))


class BudgetAndFallbackTests(HarnessTestCase):
    def test_step_limit_falls_back_to_the_pipeline_and_says_so(self):
        loop = call("list_sql_templates")
        result, _ = self.run_agent("Who must approve a material outsourcing arrangement?", loop, loop, max_iterations=2)
        self.assertTrue(result.agent.fallback)
        self.assertEqual(result.agent.termination, "iteration_limit")
        self.assertEqual(result.decision, Decision.ANSWER)  # the deterministic pipeline answered
        self.assertIn("did not finish within 2 steps", result.limitations[0])

    def test_transport_error_falls_back(self):
        result, _ = self.run_agent("Who must approve a material outsourcing arrangement?", HarnessError("kimi HTTP 401: bad key"))
        self.assertEqual(result.agent.termination, "transport_error")
        self.assertIn("kimi HTTP 401", result.limitations[0])
        self.assertIn("Board Risk Committee", result.answer)

    def test_old_tool_outputs_are_compacted_and_can_be_re_read(self):
        result, model = self.run_agent(
            "Who must approve a material outsourcing arrangement?",
            call("search_documents", query="material outsourcing approval"),
            call("list_sql_templates"),
            call("get_evidence", evidence_id="D1"),
            lambda m: final([("A material outsourcing arrangement must be approved by the Board Risk Committee.", ["D1"])]),
            context_window=2600, recent_tool_outputs=1, token_budget=10**6,
        )
        last = model.requests[-1]
        compacted = [m["content"] for m in last if m["role"] == "tool" and m["content"].startswith("[compacted")]
        self.assertTrue(any("evidence D1" in c and "get_evidence" in c for c in compacted))
        self.assertEqual(tool_results(last)[-1]["id"], "D1")
        self.assertEqual(result.decision, Decision.ANSWER)


class EvidenceSanitizationTests(unittest.TestCase):
    def test_personal_data_in_passages_is_masked_before_the_model_sees_it(self):
        root = Path(tempfile.mkdtemp(prefix="km-harness-pii-"))
        self.addCleanup(shutil.rmtree, root, True)
        repo = Settings.from_env(llm="off", data_dir=SAMPLE_DATA)
        (root / "data" / "documents").mkdir(parents=True)
        shutil.copytree(repo.structured_dir, root / "data" / "structured")
        doc = Document()
        doc.add_heading("Section 1 Outage escalation contacts", level=1)
        doc.add_paragraph("Branch managers escalate outages to the Duty Officer on 9123 4567 within one hour.")
        doc.save(root / "data" / "documents" / "Branch_Contacts.docx")
        settings = replace(repo, data_dir=root / "data", var_dir=root / "var")
        ingest(settings)
        model = ScriptedModel(call("search_documents", query="outage escalation duty officer"),
                              final([], insufficient=True, missing="-"))
        harness = AgentHarness(settings, transport=model, limits=HarnessLimits())
        try:
            harness.ask("Who do branch managers escalate outages to?")
        finally:
            harness.close()
        passage = tool_results(model.requests[-1])[0]["results"][0]["text"]
        self.assertIn("Duty Officer", passage)
        self.assertNotIn("9123 4567", passage)


class TransportTests(unittest.TestCase):
    def test_provider_configuration_errors_are_clear(self):
        s = built_settings()
        with self.assertRaisesRegex(HarnessError, "needs an LLM"):
            make_transport(replace(s, llm="off"))
        with self.assertRaisesRegex(HarnessError, "OpenAI-compatible"):
            make_transport(replace(s, llm="anthropic"))
        with unittest.mock.patch.dict("os.environ", {"MOONSHOT_API_KEY": ""}):
            with self.assertRaisesRegex(HarnessError, "MOONSHOT_API_KEY"):
                make_transport(replace(s, llm="kimi", llm_api_key=None))
        t = make_transport(replace(s, llm="kimi", llm_api_key="k"))
        self.assertEqual((t.url, t.model), ("https://api.moonshot.ai/v1/chat/completions", "kimi-k2.6"))

    def test_cli_without_a_provider_exits_2(self):
        with unittest.mock.patch.dict("os.environ", {"KM_LLM": "off"}):
            self.assertEqual(cli_main(["agent", "Who approves outsourcing?"]), 2)

    def test_wire_format_against_a_local_server(self):
        requests: list[tuple[dict, str]] = []
        replies = [
            {"choices": [{"message": {"role": "assistant", "content": None, "reasoning_content": "plan: search",
                                      "tool_calls": [{"id": "t1", "type": "function", "function": {
                                          "name": "search_documents", "arguments": json.dumps({"query": "material outsourcing approval"})}}]}}],
             "usage": {"total_tokens": 321}},
            {"choices": [{"message": {"role": "assistant", "content": "FINAL\n" + json.dumps({"claims": [
                {"text": "A material outsourcing arrangement must be approved by the Board Risk Committee.", "citations": ["D1"]}]})}}],
             "usage": {"total_tokens": 456}},
        ]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((body, self.headers.get("Authorization")))
                data = json.dumps(replies[len(requests) - 1]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        var = Path(tempfile.mkdtemp(prefix="km-harness-wire-"))
        self.addCleanup(shutil.rmtree, var, True)
        base = built_settings()
        for name in ("documents.sqlite", "warehouse.sqlite"):
            shutil.copy(base.var_dir / name, var / name)
        settings = replace(base, var_dir=var, llm="kimi", llm_api_key="test-key",
                           llm_base_url=f"http://127.0.0.1:{server.server_port}/v1")
        harness = AgentHarness(settings)
        try:
            result = harness.ask("Who must approve a material outsourcing arrangement?")
        finally:
            harness.close()

        first, auth = requests[0]
        self.assertEqual(auth, "Bearer test-key")
        self.assertEqual(first["model"], "kimi-k2.6")
        self.assertEqual([t["function"]["name"] for t in first["tools"]],
                         ["search_documents", "list_sql_templates", "run_sql_template", "get_evidence"])
        second = requests[1][0]["messages"]
        self.assertEqual(second[2]["reasoning_content"], "plan: search")  # echoed back for thinking models
        self.assertEqual((second[3]["role"], second[3]["tool_call_id"]), ("tool", "t1"))
        self.assertEqual(result.decision, Decision.ANSWER)
        self.assertEqual(result.agent.tokens_used, 321 + 456)
        self.assertIsInstance(OpenAIChatTransport("http://x/v1", "k", "m").url, str)

if __name__ == "__main__":
    unittest.main()
