"""Tiny evaluation harness: run labelled questions, compare route, decision and cited sources."""

from __future__ import annotations

from pathlib import Path

import yaml

from .config import Settings
from .pipeline import KnowledgeAssistant


def run_eval(settings: Settings, cases_path: str | None, fail_under: float, verbose: bool = False,
             agent: bool = False, assistant=None) -> int:
    """`agent=True` answers with the agent harness. Its "route" is derived from the tools the agent
    chose to call, so in agent mode a case passes on decision and cited sources; routing is reported only."""
    path = Path(cases_path) if cases_path else settings.home / "eval" / "cases.yaml"
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))["cases"]
    if assistant is None:
        if agent:
            from .harness import AgentHarness

            assistant = AgentHarness(settings)
        else:
            assistant = KnowledgeAssistant(settings)
    passed = route_ok = decision_ok = 0
    rows = []
    try:
        for i, case in enumerate(cases, start=1):
            result = assistant.ask(case["question"])
            intent = result.route.intent.value if result.route else "-"
            exp_intent = case.get("intent", "-")
            exp_decision = case["decision"]
            cited_sources = {d.source for d in result.documents if any(d.id in c.citations for c in result.claims)}
            for sql in result.all_sql():
                if any(sql.id in c.citations for c in result.claims):
                    cited_sources.add(f"sql:{sql.template_id}")
            missing_sources = [s for s in case.get("cites", []) if s not in cited_sources]

            r_ok = intent == exp_intent
            d_ok = result.decision.value == exp_decision
            ok = (r_ok or agent) and d_ok and not missing_sources
            route_ok += r_ok
            decision_ok += d_ok
            passed += ok
            rows.append((i, "PASS" if ok else "FAIL", intent, exp_intent, result.decision.value, exp_decision, case["question"]))
            if verbose or not ok:
                note = f" missing cited sources: {missing_sources}" if missing_sources else ""
                rows.append((None, f"   -> {result.route.rationale if result.route else ''}{note}"))
    finally:
        assistant.close()

    print(f"{'#':>3}  {'result':6}  {'route (expected)':32}  {'decision (expected)':26}  question")
    for row in rows:
        if row[0] is None:
            print(row[1])
            continue
        i, status, intent, exp_intent, decision, exp_decision, question = row
        print(f"{i:>3}  {status:6}  {f'{intent} ({exp_intent})':32}  {f'{decision} ({exp_decision})':26}  {question}")

    n = len(cases)
    print(f"\nRouting accuracy:  {route_ok}/{n} = {route_ok / n:.0%}" + ("  (agent mode: informational only)" if agent else ""))
    print(f"Decision accuracy: {decision_ok}/{n} = {decision_ok / n:.0%}")
    print(f"Cases passed:      {passed}/{n} = {passed / n:.0%}")
    return 0 if passed / n >= fail_under else 1
