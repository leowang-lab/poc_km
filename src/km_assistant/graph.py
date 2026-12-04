"""Knowledge-graph stage of the ingestion ETL, built on LightRAG (optional: `km ingest --graph`).

  Extract    PDF/DOCX -> sections -> chunks, with the same extractor as the keyword index, so
             every graph entry maps to a clause that the keyword index also holds.
  Transform  1. eligibility: a document enters the graph unless catalog.yaml says `graph: false`
             2. sanitize: the content-safety policy runs on every chunk *before* any LLM sees it:
                personal data is masked, blocked content is quarantined (never sent)
             3. context header: title, version and locator are prepended for the extractor
  Load       LightRAG: the LLM extracts entities and relationships per chunk, an embedding model
             vectorizes chunks, entities and relationships. Each chunk is inserted under its
             stable chunk key, so loads are incremental (new keys in, vanished keys deleted).
             A manifest and a run report record what went in, what was held back, and why.

At question time (`KM_GRAPH=lightrag`) the graph only *finds* evidence: local mode is queried
with keywords taken from the question (no LLM call), the hits are mapped back to chunk keys,
and the original clauses are read from the SQLite index. Graph-generated text (entity and
relationship descriptions) is never cited, so validation works exactly as without the graph.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .documents import chunk_key, extract_chunks, list_documents, load_catalog
from .guardrails import Decision as GuardrailDecision
from .guardrails import GuardrailEngine, load_policy
from .llm import JSONLLM, LLMError, make_llm
from .text_utils import stem, terms

MANIFEST = "km_manifest.json"
HASH_DIM = 512
TOKENIZER_ID = "km-words-v1"


class GraphError(RuntimeError):
    pass


def _lightrag():
    try:
        import lightrag
        from lightrag import LightRAG, QueryParam
        from lightrag.utils import EmbeddingFunc, Tokenizer
    except ImportError as exc:
        raise GraphError("the knowledge-graph stage needs LightRAG: pip install -e '.[graph]'") from exc
    # LightRAG and its vector store log per-call progress; keep the CLI output to our report.
    logging.getLogger("lightrag").setLevel(logging.ERROR)
    logging.getLogger("nano-vectordb").setLevel(logging.WARNING)
    return lightrag, LightRAG, QueryParam, EmbeddingFunc, Tokenizer


# --------------------------------------------------------------------------- model adapters

class WordTokenizer:
    """Local, reversible word-level tokenizer for LightRAG's token budgets.

    LightRAG defaults to tiktoken, which downloads its vocabulary on first use; that fails on
    offline or restricted networks. Counts here are close to BPE counts for English (one token
    per word or punctuation mark, CJK characters one each). Thread-safe, shared on deepcopy.
    """

    _CJK = "㐀-鿿豈-﫿"  # CJK ideographs: one token per character
    _TOKEN = re.compile(rf"\s*[{_CJK}]|\s*[^\W{_CJK}]+|\s*[^\w\s]|\s+")

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}
        self._words: list[str] = []
        self._lock = threading.Lock()

    def encode(self, text: str, **_: Any) -> list[int]:
        out = []
        for token in self._TOKEN.findall(text):
            index = self._ids.get(token)
            if index is None:
                with self._lock:
                    index = self._ids.get(token)
                    if index is None:
                        index = len(self._words)
                        self._words.append(token)
                        self._ids[token] = index
            out.append(index)
        return out

    def decode(self, tokens: list[int]) -> str:
        return "".join(self._words[t] for t in tokens)

    def __deepcopy__(self, memo: dict) -> WordTokenizer:
        return self


def hash_embed(texts: list[str], dim: int = HASH_DIM):
    """Deterministic local embedding: signed feature hashing of stemmed terms and term pairs.

    Lexical only (no synonyms), but needs no key, no network and no model download, so the
    whole graph stage can run with just an extraction LLM. Use a real embedding model
    (KM_EMBED_PROVIDER=openai) for production-quality semantic matching.
    """
    import numpy as np

    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        stems = [stem(t) for t in terms(text)]
        features = stems + [f"{a} {b}" for a, b in zip(stems, stems[1:])]
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            vectors[row, value % dim] += 1.0 if (value >> 63) & 1 else -1.0
        norm = float(np.linalg.norm(vectors[row]))
        if norm:
            vectors[row] /= norm
    return vectors


def _embedding(settings: Settings):
    """Returns (EmbeddingFunc, fingerprint)."""
    *_, EmbeddingFunc, _ = _lightrag()
    if settings.embed_provider == "hash":
        async def embed(texts: list[str], **_: Any):
            return hash_embed(texts)

        return EmbeddingFunc(embedding_dim=HASH_DIM, func=embed, model_name=f"km-hash-{HASH_DIM}"), f"hash:{HASH_DIM}"

    try:
        import numpy as np
        import openai
    except ImportError as exc:
        raise GraphError("KM_EMBED_PROVIDER=openai needs the 'openai' package: pip install -e '.[openai]'") from exc
    import os

    key = settings.embed_api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise GraphError("KM_EMBED_PROVIDER=openai needs KM_EMBED_API_KEY (or OPENAI_API_KEY)")
    sync_client = openai.OpenAI(api_key=key, base_url=settings.embed_base_url, max_retries=2, timeout=60)
    async_client = openai.AsyncOpenAI(api_key=key, base_url=settings.embed_base_url, max_retries=2, timeout=60)
    try:  # one probe call fixes the dimension, so it never has to be configured by hand
        dim = len(sync_client.embeddings.create(model=settings.embed_model, input=["dimension probe"]).data[0].embedding)
    except Exception as exc:
        raise GraphError(f"embedding endpoint failed: {type(exc).__name__}: {getattr(exc, 'message', exc)}") from exc

    async def embed(texts: list[str], **_: Any):
        response = await async_client.embeddings.create(model=settings.embed_model, input=list(texts))
        return np.array([d.embedding for d in response.data], dtype=np.float32)

    func = EmbeddingFunc(embedding_dim=dim, func=embed, max_token_size=8192, model_name=settings.embed_model)
    return func, f"openai:{settings.embed_model}:{dim}"


def _llm_func(llm: JSONLLM | None):
    """LightRAG calls `await f(prompt, system_prompt=..., history_messages=..., **kw) -> str`."""

    async def complete(prompt: str, system_prompt: str | None = None, history_messages: list | None = None, **_: Any) -> str:
        if llm is None:
            raise GraphError("no LLM is used at question time; LightRAG asked for one")
        messages = [{"role": m["role"], "content": m["content"]} for m in (history_messages or [])]
        messages.append({"role": "user", "content": prompt})
        return await asyncio.to_thread(llm.text, system_prompt, messages)

    return complete


def _new_rag(settings: Settings, llm: JSONLLM | None, embedding, model_name: str):
    _, LightRAG, _, _, Tokenizer = _lightrag()
    # Similarity floor for vector matches. Hash vectors of unrelated texts score ~0 (+-0.05 at
    # 512 dimensions) and short keyword lists against long entity descriptions score lower than
    # with a semantic model, so the hash embedder gets a lower floor than LightRAG's 0.2 default.
    threshold = 0.1 if settings.embed_provider == "hash" else 0.2
    settings.graph_dir.mkdir(parents=True, exist_ok=True)
    return LightRAG(
        working_dir=str(settings.graph_dir),
        llm_model_func=_llm_func(llm),
        llm_model_name=model_name,
        embedding_func=embedding,
        tokenizer=Tokenizer(TOKENIZER_ID, WordTokenizer()),
        chunk_token_size=4000,  # our chunks are <= 180 words: one LightRAG chunk per clause
        chunk_overlap_token_size=0,
        entity_extract_max_gleaning=0,  # one extraction pass per chunk keeps PoC cost predictable
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": threshold},
        enable_llm_cache=True,  # re-running the ETL does not pay twice for unchanged chunks
    )


# --------------------------------------------------------------------------- manifest / report

@dataclass
class GraphRunReport:
    started_at: str
    lightrag_version: str
    extraction_llm: str
    embedding: str
    documents: int = 0
    documents_skipped: dict[str, str] = field(default_factory=dict)  # source -> reason
    chunks_eligible: int = 0
    chunks_redacted: int = 0
    chunks_quarantined: int = 0
    inserted: int = 0
    deleted: int = 0
    unchanged: int = 0
    failed: list[str] = field(default_factory=list)  # chunk keys; retried on the next run
    entities: int = 0
    relationships: int = 0
    seconds: float = 0.0

    def summary(self) -> str:
        lines = [
            f"Knowledge graph (LightRAG {self.lightrag_version}): extraction LLM {self.extraction_llm}, embeddings {self.embedding}",
            f"  documents {self.documents} ({len(self.documents_skipped)} not graph-eligible), "
            f"chunks eligible {self.chunks_eligible}, masked {self.chunks_redacted}, quarantined {self.chunks_quarantined}",
            f"  inserted {self.inserted}, deleted {self.deleted}, unchanged {self.unchanged}, failed {len(self.failed)}",
            f"  graph now holds {self.entities} entities and {self.relationships} relationships ({self.seconds:.1f}s)",
        ]
        lines += [f"  skipped {src}: {why}" for src, why in self.documents_skipped.items()]
        if self.failed:
            lines.append("  failed chunks are retried on the next `km ingest --graph`")
        return "\n".join(lines)


def read_manifest(settings: Settings) -> dict[str, Any] | None:
    path = settings.graph_dir / MANIFEST
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_manifest(settings: Settings, manifest: dict[str, Any]) -> None:
    path = settings.graph_dir / MANIFEST
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _graph_counts(settings: Settings) -> tuple[int, int]:
    import networkx as nx

    files = sorted(settings.graph_dir.rglob("graph_*.graphml"))
    if not files:
        return 0, 0
    graph = nx.read_graphml(files[0])
    return graph.number_of_nodes(), graph.number_of_edges()


# --------------------------------------------------------------------------- ETL

@dataclass
class _Prepared:
    key: str
    source: str
    locator: str
    text: str  # sanitized text with context header: what the extraction LLM sees
    redacted: bool


def _prepare(settings: Settings, report: GraphRunReport) -> tuple[list[_Prepared], dict[str, dict[str, str]]]:
    """Extract + Transform. Returns the eligible chunks and the quarantine list."""
    catalog = load_catalog(settings.documents_dir)
    guardrails = GuardrailEngine(load_policy(settings.guardrail_policy))
    prepared: list[_Prepared] = []
    quarantine: dict[str, dict[str, str]] = {}
    files = list_documents(settings.documents_dir)
    report.documents = len(files)
    for path in files:
        meta = catalog.get(path.name, {}) or {}
        if meta.get("graph", True) is False:
            report.documents_skipped[path.name] = "graph: false in catalog.yaml"
            continue
        title = str(meta.get("title", path.stem.replace("_", " ")))
        version = f" v{meta['version']}" if meta.get("version") else ""
        seen: set[str] = set()
        for chunk in extract_chunks(path):
            key = chunk_key(path.name, chunk.locator, chunk.text)
            if key in seen:
                continue
            seen.add(key)
            check = guardrails.evaluate(chunk.text, "output")
            if check.decision is GuardrailDecision.BLOCK or check.text is None:
                hits = sorted({c.guardrail_id for c in check.checks if c.status != "PASS"})
                quarantine[key] = {"source": path.name, "locator": chunk.locator, "reason": ", ".join(hits) or "blocked"}
                continue
            redacted = check.decision is GuardrailDecision.REDACT
            header = f"Document: {title}{version} ({path.name}) - {chunk.locator}"
            prepared.append(_Prepared(key, path.name, chunk.locator, f"{header}\n{check.text}", redacted))
    report.chunks_eligible = len(prepared)
    report.chunks_redacted = sum(p.redacted for p in prepared)
    report.chunks_quarantined = len(quarantine)
    return prepared, quarantine


def build_graph(settings: Settings, rebuild: bool = False, llm: JSONLLM | None = None) -> GraphRunReport:
    """Run the knowledge-graph ETL. Needs an extraction LLM (KM_GRAPH_LLM, else KM_LLM)."""
    lightrag, *_ = _lightrag()
    provider = settings.graph_llm or (settings.llm if settings.llm != "off" else None)
    if llm is None:
        if provider is None:
            raise GraphError("the graph stage needs an extraction LLM: set KM_GRAPH_LLM (kimi, openai or anthropic) or KM_LLM")
        # Endpoint/key/model overrides belong to KM_LLM's provider; reuse them only for that provider.
        same = provider == settings.llm or settings.llm == "off"
        model = settings.graph_model or (settings.model if same else None)
        llm = make_llm(provider, model, settings.llm_base_url if same else None,
                       settings.llm_api_key if same else None, settings.llm_json_mode)
    llm_name = f"{provider or 'custom'}:{llm.model}"
    embedding, embed_fp = _embedding(settings)

    started = time.perf_counter()
    report = GraphRunReport(datetime.now(timezone.utc).isoformat(timespec="seconds"), lightrag.__version__, llm_name, embed_fp)
    manifest = None if rebuild else read_manifest(settings)
    if manifest and manifest.get("embedding") != embed_fp:
        raise GraphError(f"the graph was built with embeddings {manifest.get('embedding')}, now {embed_fp}; "
                         "run `km ingest --graph --rebuild`")
    if rebuild and settings.graph_dir.exists():
        shutil.rmtree(settings.graph_dir)

    prepared, quarantine = _prepare(settings, report)
    loaded: dict[str, dict[str, Any]] = dict((manifest or {}).get("chunks", {}))
    wanted = {p.key: p for p in prepared}
    to_insert = [p for p in prepared if loaded.get(p.key, {}).get("status") != "processed"]
    to_delete = [k for k in loaded if k not in wanted]
    report.unchanged = len(prepared) - len(to_insert)

    async def run() -> None:
        rag = _new_rag(settings, llm, embedding, llm_name)
        await rag.initialize_storages()
        try:
            for key in to_delete:
                await rag.adelete_by_doc_id(key)
                loaded.pop(key, None)
                report.deleted += 1
            if to_insert:
                # Retry previously failed chunks cleanly.
                stale = [p.key for p in to_insert if p.key in loaded]
                for key in stale:
                    await rag.adelete_by_doc_id(key)
                await rag.ainsert([p.text for p in to_insert], ids=[p.key for p in to_insert],
                                  file_paths=[f"{p.source} | {p.locator}" for p in to_insert])
                statuses = await rag.doc_status.get_by_ids([p.key for p in to_insert])
                for p, status in zip(to_insert, statuses):
                    state = str((status or {}).get("status", "missing")).split(".")[-1].lower()
                    loaded[p.key] = {"source": p.source, "locator": p.locator, "redacted": p.redacted, "status": state}
                    if state == "processed":
                        report.inserted += 1
                    else:
                        report.failed.append(p.key)
        finally:
            await rag.finalize_storages()

    asyncio.run(run())
    report.entities, report.relationships = _graph_counts(settings)
    report.seconds = round(time.perf_counter() - started, 2)
    runs = ((manifest or {}).get("runs") or [])[-9:] + [asdict(report)]
    _write_manifest(settings, {
        "lightrag_version": lightrag.__version__,
        "tokenizer": TOKENIZER_ID,
        "embedding": embed_fp,
        "extraction_llm": llm_name,
        "updated_at": report.started_at,
        "chunks": loaded,
        "quarantined": quarantine,
        "skipped_documents": report.documents_skipped,
        "runs": runs,
    })
    return report


# --------------------------------------------------------------------------- query time

class GraphRetriever:
    """Finds chunk keys through the graph. No LLM call: keywords come from the question."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.manifest = read_manifest(settings)
        if not self.manifest or not self.manifest.get("chunks"):
            raise GraphError("no knowledge graph has been built; run `km ingest --graph`")
        self.embedding, fingerprint = _embedding(settings)
        if fingerprint != self.manifest.get("embedding"):
            raise GraphError(f"graph embeddings are {self.manifest.get('embedding')} but {fingerprint} is configured")

    def search(self, question: str, top_k: int, chunk_limit: int) -> list[str]:
        keywords = list(dict.fromkeys(terms(question)))[:10]
        if not keywords:
            return []
        _, _, QueryParam, _, _ = _lightrag()

        async def run() -> list[str]:
            rag = _new_rag(self.settings, None, self.embedding, self.manifest.get("extraction_llm", ""))
            await rag.initialize_storages()
            try:
                param = QueryParam(mode="local", top_k=top_k, chunk_top_k=chunk_limit,
                                   ll_keywords=keywords, hl_keywords=keywords, enable_rerank=False)
                result = await rag.aquery_data(question, param=param)
                if result.get("status") != "success":  # e.g. "Query returned no results"
                    return []
                chunk_ids = [c["chunk_id"] for c in result.get("data", {}).get("chunks", []) if c.get("chunk_id")]
                rows = await rag.text_chunks.get_by_ids(chunk_ids) if chunk_ids else []
                return list(dict.fromkeys(r["full_doc_id"] for r in rows if r and r.get("full_doc_id")))
            finally:
                await rag.finalize_storages()

        try:
            return asyncio.run(run())
        except GraphError:
            raise
        except Exception as exc:  # storage, embedding or LightRAG errors: caller falls back to keywords
            raise GraphError(f"{type(exc).__name__}: {exc}") from exc


def graph_status(settings: Settings) -> dict[str, Any] | None:
    manifest = read_manifest(settings)
    if not manifest:
        return None
    last = (manifest.get("runs") or [{}])[-1]
    return {
        "updated_at": manifest.get("updated_at"),
        "chunks": sum(1 for c in manifest.get("chunks", {}).values() if c.get("status") == "processed"),
        "quarantined": len(manifest.get("quarantined", {})),
        "entities": last.get("entities", 0),
        "relationships": last.get("relationships", 0),
        "embedding": manifest.get("embedding"),
        "extraction_llm": manifest.get("extraction_llm"),
    }


__all__ = ["GraphError", "GraphRetriever", "GraphRunReport", "build_graph", "graph_status", "hash_embed", "LLMError"]
