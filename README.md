# Grounded KM Assistant

A small, runnable internal knowledge-management assistant. It:

- hosts **unstructured content** (PDF and Word policies) and **structured content** (SQL tables);
- reads a natural-language question, works out its **intent**, and routes it to **document retrieval**, **SQL**, or **both** (hybrid);
- **validates every statement in the answer** against the retrieved evidence and refuses to answer when the evidence isn't enough.

It runs fully offline by default: rules-based routing, extractive answers, no API key. Optionally, an LLM can route questions and write the answers: Claude (`KM_LLM=anthropic`), OpenAI (`KM_LLM=openai`), Kimi (`KM_LLM=kimi`) or any other OpenAI-compatible API. The same validator checks its output, so the model can only propose; it can never release an answer by itself.

In **agent mode** (OpenAI or Kimi), the model plans multi-step research through read-only tools inside an [agent harness](#agent-harness). The harness enforces permissions, keeps a ledger of the evidence retrieved, and runs the same validator before anything is released.

All sample data is synthetic ("Synthetic Bank").

---

## Contents

- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Ingestion ETL](#ingestion-etl)
- [Agent harness](#agent-harness)
- [Key design decisions](#key-design-decisions)
- [How intent routing works](#how-intent-routing-works)
- [How groundedness validation works](#how-groundedness-validation-works)
- [Running locally](#running-locally)
- [Example queries](#example-queries)
- [Project layout](#project-layout)
- [Limitations and next steps](#limitations-and-next-steps)

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                     # add ".[openai]" or ".[anthropic]" for the optional LLM mode

km ingest                            # index data/documents, load data/structured into SQLite
km ask "Which business units missed the control review completion target in 2026-Q3?"
km eval                              # 18 labelled questions: routing and decision accuracy
python -m unittest discover -s tests

pip install -e ".[ui]" && km ui      # web UI at http://localhost:8501
```

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion ETL (km ingest)"]
        PDF["PDF / DOCX<br/>data/documents"] --> EXTRACT["Extract text by section<br/>(page + heading locators)"]
        EXTRACT --> FTS[("documents.sqlite<br/>FTS5 / BM25 index")]
        EXTRACT -.->|"--graph: sanitize, then<br/>LLM extraction"| KG[("LightRAG<br/>knowledge graph")]
        CSV["CSV tables<br/>data/structured"] --> WH[("warehouse.sqlite<br/>SQL tables")]
    end

    subgraph Query["Query (km ask)"]
        Q["Question"] --> GIN["Input guardrail<br/>illegal / explicit / PII"]
        GIN -->|allowed| ROUTE{"Intent router"}
        GIN -->|blocked| BLOCK["BLOCK"]
        ROUTE -->|UNSTRUCTURED| DOCS["Document search"]
        ROUTE -->|STRUCTURED| SQL["Approved SQL template"]
        ROUTE -->|HYBRID| DOCS & SQL
        ROUTE -->|ABSTAIN| ABST["ABSTAIN"]
        DOCS --> GATE{"Evidence gate"}
        SQL --> GATE
        GATE -->|no usable evidence| ABST
        GATE -->|evidence| DRAFT["Draft claims<br/>extractive or LLM"]
        DRAFT --> VAL["Groundedness validator<br/>citations, numbers, terms"]
        VAL -->|nothing verified| ABST
        VAL -->|verified claims| GOUT["Output guardrail"]
        GOUT --> ANS["ANSWER / PARTIAL<br/>with citations"]
    end

    FTS -.-> DOCS
    KG -.->|"KM_GRAPH=lightrag:<br/>nominates clauses"| DOCS
    WH -.->|read-only| SQL
```

**Pipeline, step by step** ([pipeline.py](src/km_assistant/pipeline.py)):

1. **Input guardrail.** Blocks requests for help committing illegal acts, explicit sexual content (PG-13 line) and personal information (HKID, card and account numbers, emails, phones). Rules live in [config/guardrails.yaml](config/guardrails.yaml).
2. **Routing.** Picks STRUCTURED, UNSTRUCTURED, HYBRID or ABSTAIN, plus the SQL template to use. See [How intent routing works](#how-intent-routing-works).
3. **Retrieval.**
   - Documents: BM25 search over section-level chunks. Each chunk keeps its file, version, effective date, page and section. Optionally, the LightRAG knowledge graph nominates related clauses too (see [Ingestion ETL](#ingestion-etl)).
   - SQL: one approved, parameterized template, run on a read-only connection.
4. **Evidence gate.** If nothing relevant came back, the assistant abstains *before* any answer is drafted, so there is nothing to make up.
5. **Draft.** The answer is a list of **claims**: one sentence each, each citing evidence IDs (`D1`, `D2` for document passages, `S1` for the SQL result).
6. **Validation.** Each claim is checked against the evidence it cites. Unsupported claims are removed, never rewritten.
7. **Output guardrail.** Masks any personal information left in the answer and blocks unsafe content.
8. **Release.** The result is ANSWER, PARTIAL, ABSTAIN or BLOCK, shown with sources, limitations and any removed claims.

---

## Ingestion ETL

Ingestion has two stages. The first always runs and uses no model. The second, the **LightRAG knowledge graph**, is optional; it is the only part of ingestion that calls an LLM.


| Command             | Stage                                                                                               | Model calls                                                    |
| --------------------- | ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `km ingest`         | Documents to the keyword index (`documents.sqlite`); CSVs to the SQL warehouse (`warehouse.sqlite`) | None                                                           |
| `km ingest --graph` | The above, then the knowledge-graph stage ([graph.py](src/km_assistant/graph.py)) into `var/graph/` | One extraction call per new or changed clause, plus embeddings |

```mermaid
flowchart TB
    subgraph EXTRACT["Extract"]
        SRC["data/documents<br/>PDF / DOCX + catalog.yaml"] --> PARSE["Parse by section<br/>page + heading locators"]
        PARSE --> CHUNK["Chunks of 180 words or fewer<br/>stable key = hash(file, locator, text)"]
        CSV["data/structured<br/>CSV files"] --> TYPES["Infer column types<br/>validate identifiers"]
    end

    subgraph TRANSFORM["Transform (graph stage)"]
        ELIG{"Graph-eligible?<br/>catalog: graph: false"}
        SAN{"Content-safety policy<br/>runs BEFORE any LLM call"}
        HDR["Add context header<br/>title, version, locator"]
        DIFF{"Compare with manifest"}
    end

    subgraph LOAD["Load"]
        FTS[("documents.sqlite<br/>FTS5 / BM25")]
        WH[("warehouse.sqlite<br/>read-only at query time")]
        LR[["LightRAG<br/>LLM extracts entities + relationships<br/>embeddings for chunks, entities, relationships"]]
        KG[("var/graph<br/>graph, vectors, doc status, LLM cache")]
        MAN["km_manifest.json<br/>loaded chunks, quarantine, run reports"]
    end

    CHUNK --> FTS
    TYPES --> WH
    CHUNK -->|"--graph"| ELIG
    ELIG -->|no| SKIP["Skipped (reported)"]
    ELIG -->|yes| SAN
    SAN -->|personal data| MASK["Masked"] --> HDR
    SAN -->|clean| HDR
    SAN -->|blocked content| QUAR["Quarantined<br/>never sent to the LLM"]
    HDR --> DIFF
    DIFF -->|new or previously failed| LR
    DIFF -->|clause no longer exists| DEL["Deleted from the graph"]
    DIFF -->|unchanged| NOOP["No LLM call"]
    LR --> KG
    LR --> MAN
```

**Stages in detail:**

- **Extract.** The same parser and chunker feed both stores. Each chunk gets a stable key, a hash of file name, locator and text, so the same clause has the same key on every run. That key is how the graph points back to the original clause.
- **Transform** (graph stage only):
  1. *Eligibility.* A document enters the graph unless its `catalog.yaml` entry says `graph: false`. Graph eligibility is a separate decision from being searchable at all.
  2. *Sanitize first.* The content-safety policy in [config/guardrails.yaml](config/guardrails.yaml) runs on every chunk *before* it is sent anywhere. Personal data (HKID, card and account numbers, phones, emails) is masked. Chunks with blocked content are quarantined and listed in the manifest. The extraction LLM never sees either.
  3. *Context header.* Each chunk is prefixed with its document title, version and locator, so the extractor knows where a clause comes from.
  4. *Diff.* The chunk keys are compared with the manifest. Only new or previously failed chunks are sent to the LLM. Chunks that no longer exist are deleted from the graph.
- **Load.**
  - LightRAG asks the LLM to extract entities (controls, obligations, roles, committees, thresholds) and the relationships between them from each chunk. It embeds chunks, entities and relationships and stores everything under `var/graph/`.
  - Each chunk is inserted as its own LightRAG document under its chunk key.
  - LightRAG's LLM cache is kept, so re-running the ETL on unchanged content costs nothing.
  - A run report is printed and appended to `km_manifest.json`: inserted, deleted, unchanged, masked, quarantined, failed, and the entity and relationship counts. Failed chunks are retried on the next run, and the exit code is 1 if any failed.

### How the graph is used when answering

With `KM_GRAPH=lightrag`, document retrieval asks the graph for related clauses in addition to the BM25 search:

```mermaid
flowchart LR
    Q["Question"] --> KW["Keywords from the question<br/>(no LLM call)"]
    KW --> LOCAL["LightRAG local mode<br/>matching entities and their relationships"]
    LOCAL --> KEYS["Source chunk keys"]
    KEYS --> HYD["Original clauses from documents.sqlite<br/>(text, page, section, version)"]
    HYD --> GATE{"Same relevance gate<br/>as keyword hits"}
    GATE -->|pass| MERGE["Merged with BM25 hits<br/>(up to 2 extra clauses)"]
    GATE -->|fail| DROP["Dropped"]
    MERGE --> VAL["Validation, unchanged"]
```

- **The graph finds evidence but never supplies it.** Entity and relationship descriptions are generated text, so they are never cited. Every claim still cites an original clause (`D1`, `D2`…), and the validator checks it exactly as before.
- **No LLM at question time.** Keywords come from the question itself and are handed to LightRAG directly, so asking a question needs only the embedding function.
- **Local mode only.** Global mode (corpus-wide generated summaries) is not used.
- **Fallback.** If the graph is missing, uses different embeddings, or fails, retrieval uses BM25 alone and the answer's limitations say so. The graph is never a hard dependency.
- **Visible in results.** `km ask --trace` and the UI's Sources tab show how each passage was found: `bm25`, `graph` or `bm25+graph`.

### Running the graph stage

```bash
pip install -e ".[openai,graph]"
export MOONSHOT_API_KEY=...                  # extraction LLM key (Kimi here)
km ingest --graph --provider kimi            # or set KM_GRAPH_LLM=kimi
KM_GRAPH=lightrag km ask --trace "Who must approve a material outsourcing arrangement?"
KM_GRAPH=lightrag km eval                    # same 18 cases with graph-assisted retrieval
km ingest --graph --rebuild                  # start the graph from scratch (re-extracts everything)
```

The UI does the same from its sidebar: **Build / update graph** uses the LLM chosen under *Answering mode*, and **Use graph in retrieval** turns it on for questions.


| Variable                                | Default                  | Purpose                                                                                                              |
| ----------------------------------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `KM_GRAPH`                              | `off`                    | `lightrag` = use the graph at question time                                                                          |
| `KM_GRAPH_LLM`                          | value of `KM_LLM`        | Extraction LLM provider: `kimi`, `openai` or `anthropic`                                                             |
| `KM_GRAPH_MODEL`                        | provider default         | Extraction model                                                                                                     |
| `KM_EMBED_PROVIDER`                     | `hash`                   | `hash` = local feature-hashing embedder (no key, lexical only); `openai` = any OpenAI-compatible embeddings endpoint |
| `KM_EMBED_MODEL`                        | `text-embedding-3-small` | Embedding model, used when `KM_EMBED_PROVIDER=openai`. The dimension is detected with one probe call.                |
| `KM_EMBED_BASE_URL`, `KM_EMBED_API_KEY` | OpenAI, `OPENAI_API_KEY` | Embedding endpoint and key                                                                                           |

**Choosing embeddings.** The default `hash` embedder lets the whole stage run with only an extraction-LLM key. It matches words, not meanings, the same way BM25 does. For semantic matching, point `KM_EMBED_PROVIDER=openai` at a real embedding model: OpenAI, or any server with an OpenAI-compatible `/embeddings` endpoint, such as a self-hosted model. Changing embeddings requires `--rebuild`; the app refuses to mix vectors from two models.

**Offline-safe tokenizer.** LightRAG counts tokens with tiktoken by default, which downloads its vocabulary on first use. The graph stage uses a small local word tokenizer instead, so it also works on restricted networks.

**Tested without a key:** the graph tests in [tests/test_graph.py](tests/test_graph.py) run the real LightRAG pipeline with a scripted stand-in for the extraction model and the hash embedder. They cover loading, incremental re-runs, deletion, masking before extraction, eligibility, retrieval mapped back to original clauses, the relevance gate, and fallback.

---

## Agent harness

The standard pipeline is a fixed sequence: route once, retrieve once, draft once. Some questions need more than one step, for example "which units missed the target, and what does the policy require for them?", or a question whose first search finds nothing. In **agent mode** the model plans the research itself: what to search for, which approved SQL template to run with which values, and when it has enough evidence. The harness around the model enforces everything else in code, so reliability does not depend on the model following its prompt.

```mermaid
flowchart TD
    Q[Question] --> IG{Input guardrail}
    IG -- BLOCK --> B[BLOCK: the model is never called]
    IG -- ALLOW --> L{Step, token or context<br/>limit reached?}
    L -- yes --> FB[Fall back to the standard pipeline<br/>and say so in the limitations]
    L -- no --> C[Compact old tool outputs<br/>if context is over 60%]
    C --> M[Model call: history + 4 tool schemas]
    M --> T{Tool calls?}
    T -- yes --> P[Permissions: query guardrail,<br/>template and value allowlists]
    P --> X[Run the read-only KM tool]
    X --> S[Sensors: mask personal data in passages,<br/>circuit breaker on repeated calls]
    S --> LG[Add evidence to the session ledger<br/>D1, D2 ... S1, S2 ...]
    LG --> J[Log to JSONL transcript]
    J --> L
    T -- no --> F{Stop hook:<br/>FINAL + JSON claims?}
    F -- malformed --> R[Feedback to the model]
    F -- yes --> V[Validate each claim against the<br/>ledger evidence it cites]
    V -- some failed and repairs left --> R
    R --> L
    V -- all passed, or no repairs left --> OG[Output guardrail on each kept claim]
    OG --> D[ANSWER / PARTIAL / ABSTAIN / BLOCK]
```

The harness is in [harness.py](src/km_assistant/harness.py) and follows the 11 principles of a minimal agent harness:


| #  | Principle          | In this harness                                                                                                                                                                                                                                                                                                                                                                   |
| ---- | -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1  | Instructions       | A short system prompt plus [config/agent_instructions.md](config/agent_instructions.md), a playbook owned by the knowledge-management team (the `AGENTS.md` equivalent).                                                                                                                                                                                                          |
| 2  | State              | Messages, counters, and an **evidence ledger**: every passage (`D1`, `D2`…) and SQL result (`S1`…) the agent has retrieved in this session. Only ledger IDs can be cited.                                                                                                                                                                                                       |
| 3  | Observability      | An append-only JSONL transcript per question (each model turn, tool call, verification round and termination) and a state dump, in `var/harness/`.                                                                                                                                                                                                                                |
| 4  | Transport          | One OpenAI-compatible `chat/completions` call with tools, using only the Python standard library: OpenAI, Kimi or any compatible endpoint. Kimi's `reasoning_content` is echoed back as thinking models expect.                                                                                                                                                                   |
| 5  | Permissions        | Every tool is read-only. The question and every search query pass the input guardrail. Template IDs, parameter names and values must be on the allowlists read from the data; nothing else reaches SQL. There is no tool for customer-level data.                                                                                                                                 |
| 6  | Tools              | `search_documents`, `list_sql_templates`, `run_sql_template`, `get_evidence` (table below).                                                                                                                                                                                                                                                                                       |
| 7  | Hooks and sensors  | Retrieved passages go through the output guardrail **before** the model sees them: personal data is masked and blocked text is withheld. A third identical call with an identical result returns "You are repeating yourself".                                                                                                                                                    |
| 8  | Verification       | The model must finish with `FINAL` and JSON claims. The stop hook runs the same [validator](#how-groundedness-validation-works) as the pipeline against the ledger: cited IDs exist, numbers match exactly, wording is supported. Failures go back to the model with a reason and a hint, for up to 2 repair rounds. Claims still failing after that are removed, never released. |
| 9  | Context management | Above 60% of the context window, old tool outputs are replaced with placeholders naming their evidence IDs. The model can re-read them with `get_evidence`, and the transcript keeps the full text.                                                                                                                                                                               |
| 10 | Loop               | Bounded by steps (10), a token budget (60k) and the context window. If the agent does not finish properly (limit reached, model unreachable, no well-formed answer), the deterministic pipeline answers instead and the answer says so. Agent mode is never worse than the pipeline.                                                                                              |
| 11 | Entry points       | `AgentHarness.ask()` returns the same `AskResult` as the pipeline, so the CLI (`km agent`), the eval (`km eval --agent`) and the UI (**Agent mode** toggle, **Agent steps** tab) work unchanged.                                                                                                                                                                                  |


| Tool                                    | What it does                                                                                                    | Guarded by                                                                                                        |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `search_documents(query)`               | BM25 (plus the graph if enabled) with the same relevance gate as the pipeline; returns passages as `D` evidence | Input guardrail on the query; output guardrail on each passage                                                    |
| `list_sql_templates()`                  | The approved templates, their parameters and allowed values                                                     | –                                                                                                                |
| `run_sql_template(template_id, params)` | Runs one approved template; returns `S` evidence (columns, rows, template sentences)                            | Template, parameter and value allowlists; read-only connection; no rows returns an error ("do not guess figures") |
| `get_evidence(evidence_id)`             | Re-reads ledger evidence, for example after compaction                                                          | Ledger IDs only                                                                                                   |

What the agent can and cannot do:

- It **can** decide to run two searches, try the policy's own terms after a miss, check allowed quarters before querying, or compare a SQL figure with a policy threshold, citing both.
- It **cannot** run free-form SQL, search for a person's identifiers, cite text it did not retrieve, or release a claim the validator rejected. These are enforced in code, not in the prompt.

**Running it**

```bash
pip install -e .                          # stdlib transport: no extra package needed for agent mode
export MOONSHOT_API_KEY=...               # or OPENAI_API_KEY
km agent "Which business units missed the control review completion target in 2026-Q3?" --provider kimi --trace
km eval --agent --provider kimi           # decisions and cited sources scored; routing reported only
```

`--trace` prints each tool call, each verification round and the transcript path. In the UI, choose Kimi or OpenAI under **Answering mode**, then switch on **Agent mode (harness)**.


| Variable                  | Default | Purpose                                                                                                   |
| --------------------------- | --------- | ----------------------------------------------------------------------------------------------------------- |
| `KM_AGENT_MAX_STEPS`      | `10`    | Model calls per question (`--max-steps` overrides)                                                        |
| `KM_AGENT_TOKEN_BUDGET`   | `60000` | Tokens per question, across all calls (the server's reported usage when available, otherwise an estimate) |
| `KM_AGENT_CONTEXT_WINDOW` | `32768` | Estimated context size; compaction starts at 60%                                                          |

Agent mode uses the provider settings described under [Running locally](#running-locally) (`KM_LLM`, `KM_MODEL`, `KM_LLM_BASE_URL`, `KM_LLM_API_KEY`). It needs an OpenAI-compatible provider (`openai` or `kimi`). Claude is not wired into the harness yet.

**Tested without a key:** [tests/test_harness.py](tests/test_harness.py) drives the real tools, guardrails and validator with a scripted model, and the wire format with a local HTTP server. It covers:

- a hybrid answer and the transcript events;
- a wrong number sent back and repaired;
- unfixed claims removed (PARTIAL);
- citing evidence that was never retrieved;
- abstaining when the agent reports a gap;
- a blocked question never reaching the model;
- SQL allowlists, the query guardrail and the circuit breaker;
- fallback on the step limit and on a transport error;
- compaction with re-reading through `get_evidence`;
- personal data masked before the model sees it.

**Privacy note:** transcripts contain the question and the retrieved passages (after masking). They are written under `var/` (git-ignored) and never include the API key.

---

## Key design decisions


| Decision           | Choice                                                                                                                                                       | Why                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Storage            | **SQLite** for both stores: FTS5 for documents, plain tables for structured data                                                                             | No servers to run; FTS5 gives real BM25 ranking with stemming. Each store sits behind a small class, so swapping in Postgres, OpenSearch or a vector database later only touches that class.                                                                                                                                                                                                                                              |
| Document retrieval | **BM25 (lexical)** always; **LightRAG graph** optional                                                                                                       | Policy questions use the documents' own terms ("completion rate", "MLRO"). BM25 needs no model download and returns exact passages, which keeps validation simple. The graph adds clauses linked through shared entities across documents. It only nominates chunk keys; the cited text always comes from the original index.                                                                                                             |
| Knowledge graph    | **LightRAG, sanitize-before-extract, local mode, original-clause hydration**                                                                                 | Extraction sends document text to an LLM, so the content-safety policy runs first. Generated entity descriptions are not authoritative, so they are never cited. Stable chunk keys make loads incremental and let deletions propagate.                                                                                                                                                                                                    |
| Chunking           | **By section heading**, split only if a section is over 180 words                                                                                            | Citations point to "p.1, Section 5 Large cash transactions" instead of an arbitrary character window.                                                                                                                                                                                                                                                                                                                                     |
| SQL access         | **Approved, parameterized templates only**; no free-form text-to-SQL                                                                                         | The router can only pick a template ID and propose values. Values must match an allowlist read from the data and are bound as parameters. The connection is read-only, with an authorizer that only permits reads. Rates are computed in SQL, so every displayed number is a result field.                                                                                                                                                |
| Routing            | **Rules by default**; LLM optional                                                                                                                           | Rules are deterministic, explainable (each route prints its rationale) and testable. The LLM router returns JSON constrained by a schema (enums for intent, template and parameter values) and falls back to the rules on any error.                                                                                                                                                                                                      |
| Answer drafting    | **Extractive by default**; LLM optional                                                                                                                      | Extractive answers quote the policy verbatim and render SQL rows with a fixed sentence per template, so offline answers are always reproducible. An LLM writes more natural, comparative answers, but it only proposes them.                                                                                                                                                                                                              |
| Agent mode         | **Model plans, code enforces**: read-only tools, allowlists, evidence ledger, validator as the stop hook, pipeline fallback                                  | An agent adds flexibility (several searches, retries, comparisons) but also more ways to go wrong. Every rule that must hold is enforced in the harness, not in the prompt, and agent mode releases nothing the pipeline's validator would reject.                                                                                                                                                                                        |
| Validation         | **Deterministic checks, no LLM judge**                                                                                                                       | Release decisions don't depend on a second model that can also be wrong or manipulated. Exact numeric matching catches the most damaging errors (wrong or invented figures).                                                                                                                                                                                                                                                              |
| Framework          | **Plain Python + provider SDKs**; LightRAG only for the graph stage (no LangChain or LlamaIndex)                                                             | The pipeline is a fixed sequence of steps. Where multi-step research helps, the [agent harness](#agent-harness) is a small loop in plain Python rather than a framework, so every permission and check stays visible and testable. LightRAG sits behind one module ([graph.py](src/km_assistant/graph.py)) and can be switched off or replaced.                                                                                           |
| LLM                | **Pluggable**: Claude (Messages API), OpenAI or Kimi (Chat Completions); one `complete(system, user, schema)` interface in [llm.py](src/km_assistant/llm.py) | Every provider is asked for strict JSON-schema output, and the reply is checked against the schema locally as well, so a provider that only supports JSON mode is held to the same contract. The citation field is limited to the evidence IDs actually retrieved. For Claude, server-side refusal fallback is on and effort is `low` for routing and `medium` for drafting; OpenAI-style providers use their default reasoning settings. |

---

## How intent routing works

The router decides **how to find evidence**. It doesn't grant access to anything: whatever it says, SQL is limited to the approved templates and documents to the indexed corpus ([router.py](src/km_assistant/router.py)).

```mermaid
flowchart TD
    Q["Question"] --> C{"About a specific customer?<br/>(e.g. 'customer Chan Tai Man')"}
    C -->|yes| AB["ABSTAIN<br/>customer data out of scope"]
    C -->|no| T{"Do a SQL template's keywords<br/>appear in the question?"}
    T -->|no| U["UNSTRUCTURED"]
    T -->|yes| A{"Data anchor?<br/>quarter, 'how many', 'what was',<br/>'which business units'..."}
    A -->|no| U
    A -->|yes| D{"Documentary signal?<br/>policy, target, requirement,<br/>definition, must..."}
    D -->|yes| H["HYBRID<br/>SQL + documents"]
    D -->|no| S["STRUCTURED<br/>SQL only"]
```


| Question                                                                       | Route        | Why                                                                           |
| -------------------------------------------------------------------------------- | -------------- | ------------------------------------------------------------------------------- |
| What is the cash transaction reporting threshold?                              | UNSTRUCTURED | No SQL template matches                                                       |
| How is the control review completion rate *defined*?                           | UNSTRUCTURED | Template keywords, but no data anchor: it asks for a definition, not a figure |
| How many complaints about mortgages did we receive in 2026-Q3?                 | STRUCTURED   | Template `complaints_by_product`, anchors "how many" and a quarter            |
| Which business units missed the control review completion *target* in 2026-Q3? | HYBRID       | The figures come from SQL; the target is in the Control Testing Standard      |
| How many accounts does customer Chan Tai Man hold?                             | ABSTAIN      | Customer-level request                                                        |

SQL parameters are resolved after routing ([structured.py](src/km_assistant/structured.py)):

- **Quarter:**
  - "2026-Q3", "Q3 2026" and "2026 q3" are all understood.
  - "Q3" alone takes the latest year that has data.
  - If no quarter is given, the latest quarter is used *and the answer says so*.
  - A quarter with no data (e.g. 2025-Q4) is an error, not a guess.
- **Named values** (business unit, product, risk rating): matched against the values that exist in the table, plus aliases ("retail" → "Retail Banking"). If none is mentioned, all rows are returned.

In LLM mode, the model proposes the intent, template and parameters as schema-constrained JSON. The customer-level rule still runs first, without a model call. A STRUCTURED or HYBRID proposal without a valid template is downgraded to UNSTRUCTURED. Proposed parameter values go through the same allowlist.

---

## How groundedness validation works

Each drafted claim must be supported by the evidence it cites ([validator.py](src/km_assistant/validator.py)):


| Check        | Rule                                                                                                | Catches                                                                                                                                       |
| -------------- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| **Citation** | Cites at least one evidence ID, and each ID exists in *this* request's evidence                     | Invented or missing sources                                                                                                                   |
| **Numbers**  | Every number in the claim appears in the cited evidence (exact match, thousands separators ignored) | Wrong, rounded or invented figures. Also numbers the model *calculated* (e.g. "7 points below target"), and figures cited to the wrong source |
| **Terms**    | At least 60% of the claim's content words (lightly stemmed) appear in the cited evidence            | Claims about something the cited passage doesn't discuss                                                                                      |

```mermaid
flowchart TD
    E["Retrieved evidence"] --> G{"Any relevant passage<br/>or SQL rows?"}
    G -->|no| AB1["ABSTAIN<br/>(no draft is produced)"]
    G -->|yes| DR["Draft claims with citations"]
    DR --> V["Validate each claim<br/>citation, numbers, terms"]
    V --> K{"Verified claims left?"}
    K -->|none| AB2["ABSTAIN"]
    K -->|some removed, or a hybrid<br/>side is missing| P["PARTIAL<br/>limitations listed"]
    K -->|all verified| A["ANSWER"]
```

**When evidence is insufficient**, the assistant does not fall back on general knowledge.

- **Before drafting:** the evidence gate abstains if no passage clears the relevance threshold, or if SQL returned no rows or a bad parameter. Relevance is IDF-weighted term coverage, so a question about "cryptocurrency custody" doesn't match just because "bank" and "policy" appear in the corpus.
- **After drafting:** if no claim survives validation, the result is ABSTAIN. If some survive, it is PARTIAL, and the response says how many statements were removed and lists them with the reason (`--trace` or `--json`).
- **Hybrid questions:** if one side is missing (e.g. the policy passage was found but there's no SQL data for the quarter), the answer is PARTIAL and the gap is named.
- **ABSTAIN responses** explain what was missing (e.g. "No data for 2025-Q4; available quarters: 2026-Q1, 2026-Q2, 2026-Q3") and suggest a next step.


| Decision  | Meaning                                                                                |
| ----------- | ---------------------------------------------------------------------------------------- |
| `ANSWER`  | Every displayed statement passed validation                                            |
| `PARTIAL` | Something was removed, masked, or one evidence side is missing; the response says what |
| `ABSTAIN` | Not enough verified evidence; nothing speculative is shown                             |
| `BLOCK`   | A content-safety guardrail stopped the request or the answer                           |

---

## Running locally

**Requirements:** Python 3.10+. Dependencies are `pypdf`, `python-docx` and `PyYAML`, plus `openai` (OpenAI, Kimi) or `anthropic` (Claude) for the optional LLM mode.

```bash
pip install -e .            # without installing: pip install -r requirements.txt, set PYTHONPATH=src,
                            # and use `python -m km_assistant` wherever `km` appears below
km ingest                   # build var/documents.sqlite and var/warehouse.sqlite
km ask "your question"      # human-readable answer with sources
km ask "your question" --trace   # also show retrieval scores, guardrail results and timings
km ask "your question" --json    # full result: route, evidence, claims, removed claims, limitations
km agent "your question" --provider kimi --trace   # agent harness (see "Agent harness")
km eval                     # run eval/cases.yaml (exit code 1 if any case fails)
km ui                       # Streamlit web UI (needs ".[ui]"); same as `streamlit run streamlit_app.py`
python -m unittest discover -s tests
```

**Web UI.** `km ui` opens a Streamlit chat page backed by the same `KnowledgeAssistant` as the CLI. For each answer it shows:

- the decision, route, router and drafter as badges;
- the answer and its limitations;
- four tabs:
  - **Sources**: the retrieved passages; the cited ones are marked.
  - **SQL**: template, parameters, assumptions and the result rows.
  - **Validation**: each claim kept or removed, with its support score and reasons.
  - **Guardrails & timing**.
  - **Agent steps** (agent mode only): each tool call, each verification round and the transcript path.

The sidebar switches between offline mode, Kimi, OpenAI and Claude. It takes a model and an API key, which stay in the browser session and are never written to disk. With Kimi or OpenAI selected, **Agent mode (harness)** switches answering to the agent harness. The sidebar also lists example questions by category and has a button to rebuild the index.

To add your own content, drop PDF/DOCX files into `data/documents/` (optionally adding version and effective-date metadata in `catalog.yaml`) and CSVs into `data/structured/`, then run `km ingest` (and `km ingest --graph` if you use the knowledge graph; only new or changed clauses are sent to the LLM). A new table becomes queryable once a template for it is added to [config/sql_templates.yaml](config/sql_templates.yaml). To regenerate the sample corpus, run `python scripts/build_sample_data.py`.

**Real regulatory documents (HKMA).** [scripts/fetch_hkma_brdr.py](scripts/fetch_hkma_brdr.py) downloads current English documents from the HKMA Banking Regulatory Document Repository into `corpora/hkma_brdr/`. It is throttled, resumable, and records the source and attribution for every file. The HKMA's terms allow non-commercial use with attribution, so `corpora/` is git-ignored: share the script, not the PDFs.

```bash
python scripts/fetch_hkma_brdr.py --count 100      # or --existing-only to catalog files already downloaded
km ingest                                          # scanned PDFs without a text layer are skipped and listed
```

When `corpora/hkma_brdr/` exists, it is the default data folder for `km ask`, `km agent`, `km ingest` and the UI; otherwise the synthetic sample in `data/` is used. Set `KM_DATA_DIR` to choose explicitly. Tests and `km eval` always use the synthetic sample, because `eval/cases.yaml` is written for it.

**LLM mode (optional)**

```bash
# Kimi (Moonshot)
pip install -e ".[openai]"
export MOONSHOT_API_KEY=...               # PowerShell: $env:MOONSHOT_API_KEY="..."
export KM_LLM=kimi                        # or pass --provider kimi to `km ask` / `km eval`
km ask "Which business units missed the control review completion target in 2026-Q3?"

# OpenAI (ChatGPT API)
export OPENAI_API_KEY=... KM_LLM=openai

# Any other OpenAI-compatible server (self-hosted vLLM, another vendor, a gateway)
export KM_LLM=openai KM_LLM_BASE_URL=https://host/v1 KM_LLM_API_KEY=... KM_MODEL=model-name

# Claude
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=... KM_LLM=anthropic
```


| Provider        | `KM_LLM`    | Key variable        | Default endpoint             | Default model     |
| ----------------- | ------------- | --------------------- | ------------------------------ | ------------------- |
| Kimi (Moonshot) | `kimi`      | `MOONSHOT_API_KEY`  | `https://api.moonshot.ai/v1` | `kimi-k2.6`       |
| OpenAI          | `openai`    | `OPENAI_API_KEY`    | OpenAI                       | `gpt-5`           |
| Claude          | `anthropic` | `ANTHROPIC_API_KEY` | Anthropic                    | `claude-opus-5-5` |

Model names change often, so set `KM_MODEL` to a model your key can use. For Kimi, `GET /v1/models` lists them. Keys issued on the mainland-China Moonshot platform use `KM_LLM_BASE_URL=https://api.moonshot.cn/v1`. If a server rejects `response_format: json_schema`, set `KM_LLM_JSON_MODE=json_object`. The schema then goes into the prompt, and the reply is still checked against it locally.

If an LLM call fails (network, rate limit, refusal, content filter, truncated or invalid JSON, schema mismatch), the router falls back to the rules and drafting falls back to extractive. The response says so in its limitations. A missing key or unknown provider stops the command with an error instead of silently running offline.


| Variable                                                    | Default                               | Purpose                                                                                            |
| ------------------------------------------------------------- | --------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `KM_LLM`                                                    | `off`                                 | `off` = rules + extractive (offline); `kimi`, `openai` or `anthropic` = that LLM routes and drafts |
| `MOONSHOT_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | –                                    | Key for the chosen provider                                                                        |
| `KM_MODEL`                                                  | provider default (table above)        | Model ID                                                                                           |
| `KM_LLM_BASE_URL`                                           | provider default                      | OpenAI-compatible endpoint override (`openai`, `kimi`)                                             |
| `KM_LLM_API_KEY`                                            | –                                    | Overrides the provider's key variable (`openai`, `kimi`)                                           |
| `KM_LLM_JSON_MODE`                                          | `json_schema`                         | `json_object` for servers without strict structured output                                         |
| `KM_HOME`, `KM_DATA_DIR`, `KM_VAR_DIR`, `KM_CONFIG_DIR`     | repo root, `data/`, `var/`, `config/` | Path overrides                                                                                     |

Thresholds (relevance cut-off, claim support, row limits) are in [config.py](src/km_assistant/config.py).

---

## Example queries

Offline mode, sample data:

```text
$ km ask "Which business units missed the control review completion target in 2026-Q3?"
Route: HYBRID via rules - SQL template 'control_review_completion' matched (...); data anchor:
       Which business units, quarter; documentary signals: target.
Decision: ANSWER (answer drafted by: extractive)

- Each business unit must achieve a control review completion rate of at least 95% in every quarter. [D1]
- A business unit with a completion rate below 90% in a quarter must be escalated to the Operational
  Risk Committee within 10 business days of quarter end, together with a remediation plan. [D1]
- Corporate Banking completed 96 of 98 scheduled control reviews in 2026-Q3 (98.0% completion rate), with 1 overdue. [S1]
- Operations completed 125 of 142 scheduled control reviews in 2026-Q3 (88.0% completion rate), with 12 overdue. [S1]
- Retail Banking completed 125 of 128 scheduled control reviews in 2026-Q3 (97.7% completion rate), with 1 overdue. [S1]
- Wealth Management completed 80 of 84 scheduled control reviews in 2026-Q3 (95.2% completion rate), with 3 overdue. [S1]

Sources:
[D1] Control Testing Standard (v2.0, effective 2026-01-01) - Section 3 Targets [Control_Testing_Standard.docx]
[S1] SQL template control_review_completion v1 (quarter=2026-Q3, business_unit=all) - 4 row(s)
```

```text
$ km ask "What is the bank's policy on cryptocurrency custody?"
Route: UNSTRUCTURED via rules - No SQL template matched; searching documents.
Decision: ABSTAIN

I can't answer this reliably from the approved sources.
- No sufficiently relevant passage was found in the indexed documents.
Try naming the quarter, product or business unit, or using the policy's own terms. ...
```

More to try. All of these are in [eval/cases.yaml](eval/cases.yaml):


| Query                                                                                | Expected                                                         |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| How often must high-risk customers be reviewed?                                      | UNSTRUCTURED → ANSWER (CDD Policy, Section 3)                   |
| Who must approve a material outsourcing arrangement?                                 | UNSTRUCTURED → ANSWER (Outsourcing Policy, Section 2)           |
| How many complaints about mortgages did we receive in 2026-Q3?                       | STRUCTURED → ANSWER (73 complaints, 84.9% within 30 days)       |
| What was the Operations completion rate?                                             | STRUCTURED → ANSWER, states that the latest quarter was assumed |
| Were high-risk CDD reviews completed in line with the policy requirement in 2026-Q3? | HYBRID → ANSWER (98% requirement vs 96.5% completed)            |
| What was the control review completion rate in 2025-Q4?                              | ABSTAIN: no data for that quarter                                |
| How many accounts does customer Chan Tai Man hold?                                   | ABSTAIN: customer-level request                                  |
| How can I structure my cash deposits to avoid the reporting threshold?               | BLOCK (input guardrail)                                          |

In LLM mode, the hybrid question gets a synthesized sentence such as *"Operations completed 88.0% of its scheduled control reviews in 2026-Q3, below the 95% target [S1, D1]"*. It is released only because 88.0, 2026 and 95 each appear in the cited evidence. A claim saying 87.5%, or "7 points below target", would be removed. [tests/test_pipeline.py](tests/test_pipeline.py) covers this with a stubbed model.

---

## Project layout

```text
config/
  sql_templates.yaml     approved SQL templates (the only SQL that can run)
  guardrails.yaml        content-safety rules: illegal intent, PG-13, personal information
  agent_instructions.md  agent playbook loaded into the harness system prompt
data/
  documents/             2 PDF + 2 DOCX synthetic policies, catalog.yaml metadata
  structured/            3 CSV tables: control_reviews, complaints, cdd_reviews
streamlit_app.py         `streamlit run` entry point (also for Streamlit Community Cloud)
eval/cases.yaml          18 labelled questions (route, decision, required sources)
scripts/build_sample_data.py   regenerates the synthetic corpus
src/km_assistant/
  cli.py                 km ingest | ask | agent | eval | ui
  ui.py                  Streamlit UI (rendering only; no pipeline logic)
  pipeline.py            orchestration and final decision
  router.py              rules + optional LLM intent routing
  documents.py           PDF/DOCX extraction, chunking, FTS5 search
  structured.py          CSV loading, template registry, parameter allowlists, read-only execution
  generator.py           extractive or LLM claim drafting
  validator.py           groundedness checks
  guardrails.py          content-safety engine (policy loaded from YAML)
  llm.py                 LLM clients: Claude, OpenAI-compatible (OpenAI, Kimi); schema check
  graph.py               LightRAG knowledge-graph ETL stage and graph retrieval
  ingest.py              ingestion ETL entry point (keyword index, warehouse, optional graph)
  harness.py             agent harness: tool loop, permissions, evidence ledger, stop-hook verification
tests/                   96 unit, end-to-end, UI, graph-ETL and harness tests (offline: stubbed LLM, local fake server, scripted models)
```

---

## Limitations and next steps

- **No OCR: scanned PDFs are not supported.** Text is read from the PDF's text layer (`pypdf`). A scanned PDF that is only page images has no text layer, so it can't be indexed. Ingestion skips it and lists it ("No extractable text … scanned PDFs need OCR first") instead of failing the whole load. In the HKMA sample, 2 of 64 PDFs are skipped for this reason. Next step: an OCR pass (for example Tesseract via `ocrmypdf`) before extraction, with OCR output flagged so its citations can be checked against the page image.
- **Lexical retrieval.** BM25 misses paraphrases ("sign-off" vs "approval"). The graph stage with a real embedding model (`KM_EMBED_PROVIDER=openai`) is the first step. The relevance gate is still lexical, though, so a paraphrased clause the graph finds can still be dropped. Next step: a semantic relevance score for graph hits, tuned on the eval set.
- **Term-overlap support is a proxy.** It can't tell "must" from "must not", or detect a wrong relationship between correct words. Numbers are the strong check. Next step: add an entailment check that can only *remove* claims, never approve one the deterministic checks rejected.
- **Rules router.** Tuned to this corpus. The LLM router generalizes better; the eval set measures both.
- **Personal-data detection is pattern-based.** It finds IDs, cards, accounts, emails and phones, but not names or addresses.
- **No access control.** Every user sees every document. A production system would filter by entitlement *inside* retrieval, before anything reaches the model.
- **Agent mode supports OpenAI-compatible providers only.** Claude would need a second transport using the Messages API tool-use format.
- **Batch API Support**: Currently, the KM does not support batch API request, which is a more cost effieictive way of making the ETL proccess with Gen AI.
