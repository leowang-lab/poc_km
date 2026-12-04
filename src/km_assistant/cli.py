"""Command line: `km ingest`, `km ask "..."`, `km agent "..."`, `km eval`, `km ui`."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from .config import LLM_CHOICES, Settings
from .ingest import ingest
from .graph import GraphError
from .harness import HarnessError
from .llm import LLMError
from .models import AskResult
from .pipeline import KnowledgeAssistant


def _settings(args: argparse.Namespace) -> Settings:
    try:
        settings = Settings.from_env()
    except ValueError as exc:  # bad KM_* value
        raise SystemExit(f"error: {exc}") from exc
    provider = getattr(args, "provider", None)
    if provider and getattr(args, "command", "") == "ingest":
        settings = replace(settings, graph_llm=provider)
    elif provider:
        settings = replace(settings, llm=provider)
    elif getattr(args, "llm", False) and settings.llm == "off":
        settings = replace(settings, llm="anthropic")
    return settings


def format_result(result: AskResult, trace: bool = False) -> str:
    out = [f"Q: {result.question}"]
    if result.route:
        out.append(f"Route: {result.route.intent.value} via {result.route.router} - {result.route.rationale}")
    out.append(f"Decision: {result.decision.value}" + (f" (answer drafted by: {result.generator})" if result.generator != "none" else ""))
    out += ["", result.answer]
    if result.limitations and result.decision.value in ("ANSWER", "PARTIAL"):
        out += ["", "Limitations:"] + [f"- {x}" for x in result.limitations]

    cited = {c for claim in result.claims for c in claim.citations}
    sources = [f"[{d.id}] {d.citation()}" for d in result.documents if d.id in cited]
    sources += [f"[{s.id}] {s.citation()}" for s in result.all_sql() if s.id in cited]
    if sources:
        out += ["", "Sources:"] + sources
    if result.removed_claims:
        out += ["", "Removed by validation:"] + [f'- "{c.text}" ({", ".join(c.reasons)})' for c in result.removed_claims]

    if trace:
        out += ["", "Trace:"]
        for stage in ("input", "output"):
            records = [r for r in result.guardrails if r["stage"] == stage]
            if not records:
                continue
            decisions = sorted({r["decision"] for r in records})
            shadow = sorted({r["shadow_decision"] for r in records})
            hits = sorted({c["guardrail_id"] for r in records for c in r["checks"] if c["status"] != "PASS"})
            out.append(
                f"- guardrails[{stage}] x{len(records)}: decision {'/'.join(decisions)}, shadow {'/'.join(shadow)}"
                + (f", hits: {', '.join(hits)}" if hits else "")
            )
        for d in result.documents:
            out.append(f"- retrieved {d.id} via {d.retrieved_by}: {d.source} {d.locator} (bm25 {d.score}, term coverage {d.coverage})")
        for sql in result.all_sql():
            out.append(f"- sql {sql.id} {sql.template_id}: state {sql.state}, params {sql.params}")
        out.append(f"- timings (ms): {result.timings_ms}")
        if result.agent is not None:
            a = result.agent
            out.append(f"- agent: {a.provider}:{a.model}, stopped by {a.termination}, {a.iterations} model call(s), "
                       f"{a.repairs} repair round(s), ~{a.tokens_used} tokens" + (", answered by the fallback pipeline" if a.fallback else ""))
            for step in a.steps:
                out.append(f"  {step['step']}. {step['tool']}({json.dumps(step['args'], ensure_ascii=False)}) -> {step['summary']}")
            for v in a.verifications:
                status = "accepted" if v["accepted"] else "malformed" if v["malformed"] else f"{len(v['removed'])} claim(s) failed"
                out.append(f"  verification round {v['round']}: {status}")
            out.append(f"  transcript: {a.transcript}")
    return "\n".join(out)


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings(args)
    stats = ingest(settings, graph=args.graph, rebuild_graph=args.rebuild)
    docs, tables = stats["documents"], stats["warehouse"]
    print(f"Indexed {docs['documents']} documents ({docs['chunks']} chunks) into {settings.docs_db}")
    for name, reason in docs.get("skipped", {}).items():
        print(f"  skipped {name}: {reason}")
    print(f"Loaded {len(tables)} tables into {settings.warehouse_db}: " + ", ".join(f"{t} ({n} rows)" for t, n in tables.items()))
    if "graph" in stats:
        print(stats["graph"].summary())
        return 1 if stats["graph"].failed else 0
    print("Knowledge graph: not built (add --graph to run the LightRAG stage)")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    assistant = KnowledgeAssistant(_settings(args))
    try:
        result = assistant.ask(" ".join(args.question))
    finally:
        assistant.close()
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str))
    else:
        print(format_result(result, trace=args.trace))
    return 0


def cmd_agent(args: argparse.Namespace) -> int:
    from .harness import AgentHarness, HarnessLimits

    harness = AgentHarness(_settings(args), limits=HarnessLimits.from_env(max_iterations=args.max_steps))
    try:
        result = harness.ask(" ".join(args.question))
    finally:
        harness.close()
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str))
    else:
        print(format_result(result, trace=args.trace))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    import os
    import shutil
    import tempfile
    from pathlib import Path

    from .evaluate import run_eval

    settings = _settings(args)
    if args.cases is None and not os.environ.get("KM_DATA_DIR"):
        # eval/cases.yaml is written for the bundled sample data, whatever the default corpus is:
        # index that data into a temporary folder so the eval never depends on what is in var/.
        tmp = Path(tempfile.mkdtemp(prefix="km-eval-"))
        try:
            settings = replace(settings, data_dir=settings.home / "data", var_dir=tmp)
            ingest(settings)
            print(f"Eval data: bundled sample data ({settings.data_dir}), indexed into a temporary folder", end="\n\n")
            return run_eval(settings, None, args.fail_under, verbose=args.verbose, agent=args.agent)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return run_eval(settings, args.cases, args.fail_under, verbose=args.verbose, agent=args.agent)


def cmd_ui(args: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path

    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("error: the UI needs streamlit: pip install -e '.[ui]'", file=sys.stderr)
        return 2
    ui_path = Path(__file__).with_name("ui.py")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(ui_path), "--server.port", str(args.port)])


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="km", description="Grounded knowledge-management assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index data/documents and load data/structured into SQLite")
    p.add_argument("--graph", action="store_true", help="also run the LightRAG knowledge-graph stage (calls the extraction LLM)")
    p.add_argument("--rebuild", action="store_true", help="with --graph: discard the existing graph and rebuild it")
    p.add_argument("--provider", choices=LLM_CHOICES[1:], help="extraction LLM for --graph (overrides KM_GRAPH_LLM)")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question", nargs="+")
    p.add_argument("--llm", action="store_true", help="use an LLM for routing and drafting (KM_LLM if set, else anthropic)")
    p.add_argument("--provider", choices=LLM_CHOICES[1:], help="LLM provider for this run (overrides KM_LLM)")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--trace", action="store_true", help="show retrieval, guardrail and timing details")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("agent", help="answer with the agent harness (the model plans the retrieval; the harness verifies)")
    p.add_argument("question", nargs="+")
    p.add_argument("--provider", choices=("openai", "kimi"), help="LLM provider for this run (overrides KM_LLM)")
    p.add_argument("--max-steps", type=int, default=None, help="model calls per question (default 10, or KM_AGENT_MAX_STEPS)")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--trace", action="store_true", help="show the agent's steps, verification rounds and transcript path")
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("eval", help="run the labelled example questions and report routing/decision accuracy")
    p.add_argument("--cases", default=None, help="path to a cases YAML (default: eval/cases.yaml)")
    p.add_argument("--llm", action="store_true")
    p.add_argument("--provider", choices=LLM_CHOICES[1:])
    p.add_argument("--fail-under", type=float, default=1.0, help="exit 1 if accuracy is below this (0-1)")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--agent", action="store_true", help="answer with the agent harness (needs --provider openai|kimi)")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("ui", help="open the Streamlit web UI")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(func=cmd_ui)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, LLMError, GraphError, HarnessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
