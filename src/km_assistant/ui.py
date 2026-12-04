"""Streamlit UI: ask questions, see the route, the verified answer and the evidence behind it.

Run with `km ui` (or `streamlit run streamlit_app.py`). The UI calls the same
KnowledgeAssistant as the CLI; it adds no logic of its own.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import streamlit as st
import yaml

from km_assistant.config import Settings
from km_assistant.graph import GraphError, graph_status
from km_assistant.harness import AgentHarness, HarnessError
from km_assistant.ingest import ingest
from km_assistant.llm import PROVIDERS, LLMError, make_llm
from km_assistant.models import AskResult, Decision
from km_assistant.pipeline import KnowledgeAssistant

DECISION_STYLE = {
    Decision.ANSWER: ("green", ":material/check_circle:", "Every statement passed validation."),
    Decision.PARTIAL: ("orange", ":material/rule:", "Some content was removed or one evidence side is missing."),
    Decision.ABSTAIN: ("gray", ":material/help:", "Not enough verified evidence to answer."),
    Decision.BLOCK: ("red", ":material/block:", "Stopped by a content-safety guardrail."),
}
PROVIDER_LABELS = {"off": "Offline (rules + extractive)", "kimi": "Kimi (Moonshot)", "openai": "OpenAI", "anthropic": "Claude"}
EXAMPLE_GROUPS = ["Documents", "SQL", "Hybrid", "Insufficient evidence", "Blocked"]


def md(text: str) -> str:
    """Escape characters Streamlit markdown would interpret ($ starts LaTeX: HK$120,000)."""
    return text.replace("\\", "\\\\").replace("$", "\\$").replace("*", "\\*").replace("_", "\\_")


# --------------------------------------------------------------------------- data helpers

@st.cache_data(show_spinner=False)
def example_questions(cases_path: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {g: [] for g in EXAMPLE_GROUPS}
    try:
        cases = yaml.safe_load(Path(cases_path).read_text(encoding="utf-8"))["cases"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return groups
    for case in cases:
        decision, intent = case.get("decision"), case.get("intent")
        if decision == "BLOCK":
            group = "Blocked"
        elif decision == "ABSTAIN":
            group = "Insufficient evidence"
        else:
            group = {"UNSTRUCTURED": "Documents", "STRUCTURED": "SQL", "HYBRID": "Hybrid"}.get(intent, "Documents")
        groups[group].append(case["question"])
    return groups


def stores_ready(settings: Settings) -> bool:
    return settings.docs_db.exists() and settings.warehouse_db.exists()


def run_question(settings: Settings, question: str, agent: bool = False) -> AskResult:
    # A fresh assistant per question: its SQLite connections are read-only and cheap to open,
    # and Streamlit runs each rerun on a different thread.
    if agent:
        harness = AgentHarness(settings)
        try:
            return harness.ask(question)
        finally:
            harness.close()
    llm = None
    if settings.llm != "off":
        llm = make_llm(settings.llm, settings.model, settings.llm_base_url, settings.llm_api_key, settings.llm_json_mode)
    assistant = KnowledgeAssistant(settings, llm=llm)
    try:
        return assistant.ask(question)
    finally:
        assistant.close()


# --------------------------------------------------------------------------- sidebar

def sidebar(base: Settings) -> Settings:
    with st.sidebar:
        st.header("Settings")
        options = list(PROVIDER_LABELS)
        provider = st.selectbox(
            "Answering mode", options, index=options.index(base.llm), format_func=PROVIDER_LABELS.get,
            help="Offline needs no key. With an LLM, the model proposes the route and the answer; "
                 "the same deterministic validator decides what is released.",
        )
        settings = replace(base, llm=provider)
        if provider != "off":
            default_url, key_env, default_model = PROVIDERS[provider]
            model = st.text_input("Model", value=base.model or default_model)
            key = st.text_input(f"API key (default: ${key_env})", type="password",
                                help="Kept in this browser session only; never written to disk.")
            with st.expander("Advanced"):
                base_url, json_mode = None, base.llm_json_mode
                if provider != "anthropic":
                    base_url = st.text_input("Base URL", value=base.llm_base_url or default_url or "",
                                             placeholder="provider default",
                                             help="Mainland-China Moonshot keys: https://api.moonshot.cn/v1")
                    json_mode = st.radio("JSON mode", ["json_schema", "json_object"],
                                         index=["json_schema", "json_object"].index(base.llm_json_mode), horizontal=True,
                                         help="json_object for servers that reject strict json_schema output.")
            settings = replace(settings, model=model or None, llm_api_key=key or base.llm_api_key,
                               llm_base_url=base_url or None, llm_json_mode=json_mode)
        st.toggle("Agent mode (harness)", key="agent_mode", disabled=provider not in ("openai", "kimi"),
                  help="The model plans its own searches and SQL template calls; the harness verifies every "
                       "claim and sends failures back for repair. Needs OpenAI or Kimi (tool calling).")

        st.divider()
        st.subheader("Try an example")
        groups = example_questions(str(base.home / "eval" / "cases.yaml"))
        group = st.pills("Category", [g for g in EXAMPLE_GROUPS if groups[g]], default="Documents",
                         label_visibility="collapsed")
        for i, q in enumerate(groups.get(group or "", [])):
            if st.button(q, key=f"ex-{group}-{i}", width="stretch"):
                st.session_state.pending = q

        st.divider()
        st.subheader("Data")
        if stores_ready(base):
            st.caption(f"Documents: `{base.documents_dir.name}/` · Tables: `{base.structured_dir.name}/`")
        else:
            st.warning("Stores not built yet.")
        if st.button("Rebuild index (km ingest)", width="stretch"):
            with st.spinner("Indexing documents and loading tables..."):
                stats = ingest(base)
            st.success(f"{stats['documents']['documents']} documents ({stats['documents']['chunks']} chunks), "
                       f"{len(stats['warehouse'])} tables")

        st.subheader("Knowledge graph")
        status = graph_status(base)
        if status:
            st.caption(f"{status['entities']} entities · {status['relationships']} relationships · "
                       f"{status['chunks']} clauses ({status['quarantined']} quarantined) · "
                       f"extracted by `{status['extraction_llm']}` · embeddings `{status['embedding']}` · "
                       f"updated {status['updated_at']}")
        else:
            st.caption("Not built. Building calls the selected LLM once per clause.")
        use_graph = st.toggle("Use graph in retrieval", value=base.graph == "lightrag" and status is not None,
                              disabled=status is None,
                              help="The graph nominates related clauses; they pass the same relevance gate and "
                                   "validation as keyword hits.")
        settings = replace(settings, graph="lightrag" if use_graph else "off")
        if st.button("Build / update graph (km ingest --graph)", width="stretch", disabled=provider == "off",
                     help="Needs an LLM: choose one under Answering mode." if provider == "off" else None):
            try:
                with st.spinner("Extracting entities and relationships with the LLM..."):
                    report = ingest(replace(settings, graph_llm=provider), graph=True)["graph"]
            except (GraphError, LLMError) as exc:
                st.error(f"Graph build failed: {exc}")
            else:
                (st.warning if report.failed else st.success)(report.summary())

        st.divider()
        if st.button("Clear conversation", width="stretch"):
            st.session_state.history = []
    return settings


# --------------------------------------------------------------------------- result rendering

def render_result(result: AskResult) -> None:
    color, icon, meaning = DECISION_STYLE[result.decision]
    badges = st.columns([1, 1, 1, 3])
    badges[0].badge(result.decision.value, icon=icon, color=color)
    if result.route:
        badges[1].badge(result.route.intent.value, icon=":material/alt_route:", color="blue")
        badges[2].badge(f"router: {result.route.router}", color="violet")
    if result.generator != "none":
        badges[3].badge(f"drafted by: {result.generator}", color="gray")

    body = md(result.answer)
    if result.decision is Decision.BLOCK:
        st.error(body)
    elif result.decision is Decision.ABSTAIN:
        st.info(body)
    else:
        st.markdown(body)
    if result.limitations and result.decision in (Decision.ANSWER, Decision.PARTIAL):
        st.warning("**Limitations**\n\n" + "\n".join(f"- {md(x)}" for x in result.limitations))
    st.caption(meaning + (f" Route rationale: {md(result.route.rationale)}" if result.route else ""))

    cited = {c for claim in result.claims for c in claim.citations}
    names = ["Sources", "SQL", "Validation", "Guardrails & timing"] + (["Agent steps"] if result.agent else [])
    tabs = st.tabs(names)
    with tabs[0]:
        if not result.documents:
            st.caption("No document evidence was retrieved.")
        for d in result.documents:
            label = f"{'✅' if d.id in cited else '▫️'} [{d.id}] {d.title or d.source} - {d.locator}"
            with st.expander(label, expanded=d.id in cited):
                st.caption(f"{md(d.citation())} · found by: {d.retrieved_by} · bm25 {d.score} · term coverage {d.coverage}")
                st.markdown(f"> {md(d.text)}")
    with tabs[1]:
        if not result.all_sql():
            st.caption("No SQL template was run for this question.")
        for sql in result.all_sql():
            st.markdown(f"**[{sql.id}] {md(sql.title)}** · template `{sql.template_id}` v{sql.template_version} · state `{sql.state}`")
            st.json(sql.params, expanded=False)
            for note in sql.assumptions:
                st.caption(f"Assumption: {md(note)}")
            if sql.error:
                st.error(md(sql.error))
            if sql.rows:
                st.dataframe([dict(zip(sql.columns, row)) for row in sql.rows], width="stretch", hide_index=True)
            if sql.truncated:
                st.caption("Rows truncated to the configured limit.")
    with tabs[2]:
        rows = [_claim_row(c, "kept") for c in result.claims] + [_claim_row(c, "removed") for c in result.removed_claims]
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True,
                         column_config={"support": st.column_config.ProgressColumn("support", min_value=0.0, max_value=1.0, format="%.2f")})
            st.caption("A claim is kept only if every citation was retrieved, every number appears exactly in the "
                       "cited evidence, and enough of its terms are supported. Removed claims are never shown as answers.")
        else:
            st.caption("No claims were drafted.")
    with tabs[3]:
        for record in result.guardrails:
            hits = [c["guardrail_id"] for c in record["checks"] if c["status"] != "PASS"]
            st.markdown(f"- `{record['stage']}` → **{record['decision']}** (shadow: {record['shadow_decision']})"
                        + (f" · hits: {', '.join(hits)}" if hits else ""))
        if result.timings_ms:
            st.bar_chart(result.timings_ms, horizontal=True, y_label="", x_label="ms")
        with st.expander("Full result (JSON)"):
            st.json(result.to_dict(), expanded=False)
    if result.agent:
        with tabs[4]:
            render_agent(result.agent)


def render_agent(a: Any) -> None:
    st.markdown(f"**{a.provider}: {a.model}** · stopped by `{a.termination}` · {a.iterations} model call(s) · "
                f"{a.repairs} repair round(s) · ~{a.tokens_used} tokens"
                + (" · **answered by the fallback pipeline**" if a.fallback else ""))
    if a.steps:
        st.dataframe([{"#": s["step"], "tool": s["tool"], "arguments": str(s["args"]), "result": s["summary"],
                       "ok": s["ok"], "ms": s["ms"]} for s in a.steps], width="stretch", hide_index=True)
    for v in a.verifications:
        if v["accepted"]:
            st.success(f"Verification round {v['round']}: accepted ({v['kept']} claim(s))")
        elif v["malformed"]:
            st.warning(f"Verification round {v['round']}: reply was not a well-formed FINAL answer")
        else:
            st.warning(f"Verification round {v['round']}: {len(v['removed'])} claim(s) failed - "
                       + "; ".join(f"\"{md(r['text'])}\" ({', '.join(r['reasons'])})" for r in v["removed"]))
    st.caption(f"Transcript: `{a.transcript}`")


def _claim_row(claim: Any, status: str) -> dict[str, Any]:
    return {
        "status": status,
        "claim": claim.text,
        "citations": ", ".join(claim.citations),
        "support": claim.support if claim.support is not None else 0.0,
        "reasons": ", ".join(claim.reasons),
    }


# --------------------------------------------------------------------------- page

def main() -> None:
    st.set_page_config(page_title="Grounded KM Assistant", page_icon=":material/fact_check:", layout="wide")
    st.title("Grounded KM Assistant")
    st.caption("Ask about the policies (PDF/Word) or the review and complaint tables (SQL). "
               "Answers are released only when every statement is backed by cited evidence.")

    try:
        base = Settings.from_env()
    except ValueError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()
    settings = sidebar(base)
    st.session_state.setdefault("history", [])

    if not stores_ready(base):
        st.info("The document index and SQL warehouse have not been built. Use **Rebuild index** in the sidebar "
                "(or run `km ingest`).")
        st.stop()

    for question, result, mode in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(md(question))
        with st.chat_message("assistant", avatar=":material/fact_check:"):
            st.caption(mode)
            render_result(result)

    typed = st.chat_input("Ask a question, e.g. Which business units missed the control review target in 2026-Q3?")
    question = typed or st.session_state.pop("pending", None)
    if not question:
        return

    mode = PROVIDER_LABELS[settings.llm] + (f" · {settings.model or PROVIDERS[settings.llm][2]}" if settings.llm != "off" else "")
    mode += " · + knowledge graph" if settings.graph == "lightrag" else ""
    agent = bool(st.session_state.get("agent_mode")) and settings.llm in ("openai", "kimi")
    mode += " · agent harness" if agent else ""
    with st.chat_message("user"):
        st.markdown(md(question))
    with st.chat_message("assistant", avatar=":material/fact_check:"):
        st.caption(mode)
        try:
            with st.spinner("The agent is researching and the harness is verifying..." if agent
                            else "Routing, retrieving and validating..."):
                result = run_question(settings, question, agent=agent)
        except (LLMError, HarnessError) as exc:
            st.error(f"LLM not configured: {exc}")
            return
        render_result(result)
    st.session_state.history.append((question, result, mode))


if __name__ == "__main__":
    main()
