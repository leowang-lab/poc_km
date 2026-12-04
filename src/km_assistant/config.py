"""Settings, read from environment variables with sensible local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HKMA_CORPUS = Path("corpora") / "hkma_brdr"  # built by scripts/fetch_hkma_brdr.py (git-ignored)


def default_data_dir(home: Path) -> Path:
    """The downloaded HKMA corpus when present, otherwise the bundled synthetic sample data."""
    hkma = home / HKMA_CORPUS
    return hkma if (hkma / "documents").is_dir() and (hkma / "structured").is_dir() else home / "data"
LLM_CHOICES = ("off", "anthropic", "openai", "kimi")


@dataclass(frozen=True)
class Thresholds:
    # A retrieved chunk counts as relevant evidence only if it contains at least this
    # share of the question's term weight (IDF-weighted, lightly stemmed terms).
    doc_min_coverage: float = 0.4
    # A claim is supported only if at least this share of its content terms appear in
    # the evidence it cites. Numbers are checked separately and must match exactly.
    claim_min_support: float = 0.6
    max_doc_evidence: int = 4
    max_extractive_sentences: int = 3
    max_sql_rows: int = 20
    max_sql_claims: int = 8
    # Knowledge-graph (LightRAG) retrieval: clauses the graph adds beyond the keyword hits.
    # They pass the same relevance gate (doc_min_coverage) as keyword hits.
    max_graph_evidence: int = 2
    graph_top_k: int = 12  # entities considered per query (LightRAG local mode)


@dataclass(frozen=True)
class Settings:
    home: Path
    data_dir: Path
    var_dir: Path
    config_dir: Path
    llm: str  # "off", "anthropic", "openai" or "kimi"
    model: str | None  # None = the provider's default model (see llm.PROVIDERS)
    llm_base_url: str | None = None  # OpenAI-compatible endpoint override
    llm_api_key: str | None = None  # overrides the provider's own key variable
    llm_json_mode: str = "json_schema"  # or "json_object" for servers without structured output
    # Knowledge-graph stage (LightRAG). See README "Ingestion ETL".
    graph: str = "off"  # "off" or "lightrag": use the graph at question time
    graph_llm: str | None = None  # extraction LLM provider; None = same as `llm`
    graph_model: str | None = None  # extraction model; None = provider default
    embed_provider: str = "hash"  # "hash" (local, lexical, no key) or "openai" (any OpenAI-compatible endpoint)
    embed_model: str = "text-embedding-3-small"
    embed_base_url: str | None = None
    embed_api_key: str | None = None
    thresholds: Thresholds = field(default_factory=Thresholds)

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def structured_dir(self) -> Path:
        return self.data_dir / "structured"

    @property
    def docs_db(self) -> Path:
        return self.var_dir / "documents.sqlite"

    @property
    def warehouse_db(self) -> Path:
        return self.var_dir / "warehouse.sqlite"

    @property
    def graph_dir(self) -> Path:
        return self.var_dir / "graph"

    @property
    def sql_templates(self) -> Path:
        return self.config_dir / "sql_templates.yaml"

    @property
    def guardrail_policy(self) -> Path:
        return self.config_dir / "guardrails.yaml"

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        home = Path(os.environ.get("KM_HOME", REPO_ROOT))
        settings = cls(
            home=home,
            data_dir=Path(os.environ.get("KM_DATA_DIR") or default_data_dir(home)),
            var_dir=Path(os.environ.get("KM_VAR_DIR", home / "var")),
            config_dir=Path(os.environ.get("KM_CONFIG_DIR", home / "config")),
            llm=os.environ.get("KM_LLM", "off").strip().lower(),
            model=os.environ.get("KM_MODEL") or None,
            llm_base_url=os.environ.get("KM_LLM_BASE_URL") or None,
            llm_api_key=os.environ.get("KM_LLM_API_KEY") or None,
            llm_json_mode=os.environ.get("KM_LLM_JSON_MODE", "json_schema").strip().lower(),
            graph=os.environ.get("KM_GRAPH", "off").strip().lower(),
            graph_llm=(os.environ.get("KM_GRAPH_LLM") or "").strip().lower() or None,
            graph_model=os.environ.get("KM_GRAPH_MODEL") or None,
            embed_provider=os.environ.get("KM_EMBED_PROVIDER", "hash").strip().lower(),
            embed_model=os.environ.get("KM_EMBED_MODEL") or "text-embedding-3-small",
            embed_base_url=os.environ.get("KM_EMBED_BASE_URL") or None,
            embed_api_key=os.environ.get("KM_EMBED_API_KEY") or None,
        )
        if settings.graph not in ("off", "lightrag"):
            raise ValueError("KM_GRAPH must be 'off' or 'lightrag'")
        if settings.embed_provider not in ("hash", "openai"):
            raise ValueError("KM_EMBED_PROVIDER must be 'hash' or 'openai'")
        if settings.graph_llm is not None and settings.graph_llm not in LLM_CHOICES[1:]:
            raise ValueError(f"KM_GRAPH_LLM must be one of: {', '.join(LLM_CHOICES[1:])}")
        if settings.llm not in LLM_CHOICES:
            raise ValueError(f"KM_LLM must be one of: {', '.join(LLM_CHOICES)}")
        if settings.llm_json_mode not in ("json_schema", "json_object"):
            raise ValueError("KM_LLM_JSON_MODE must be 'json_schema' or 'json_object'")
        return replace(settings, **overrides) if overrides else settings
