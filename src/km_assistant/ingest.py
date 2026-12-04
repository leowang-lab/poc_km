"""Build both stores from data/: the document index and the SQL warehouse."""

from __future__ import annotations

from typing import Any

from .config import Settings
from .documents import build_index
from .structured import build_warehouse


def ingest(settings: Settings, graph: bool = False, rebuild_graph: bool = False, llm: Any = None) -> dict[str, Any]:
    """Run the ingestion ETL.

    Always (no model, no network): documents -> keyword index, CSVs -> SQL warehouse.
    With graph=True: also the LightRAG knowledge-graph stage, which calls the extraction LLM
    and the embedding model (see graph.py). The keyword index is built first, so the graph
    can only ever point at clauses that the index can hydrate.
    """
    stats: dict[str, Any] = {
        "documents": build_index(settings.docs_db, settings.documents_dir),
        "warehouse": build_warehouse(settings.warehouse_db, settings.structured_dir),
    }
    if graph:
        from .graph import build_graph

        stats["graph"] = build_graph(settings, rebuild=rebuild_graph, llm=llm)
    return stats
