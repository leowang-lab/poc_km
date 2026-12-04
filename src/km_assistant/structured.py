"""Structured content: CSV -> SQLite warehouse, and an approved, parameterised SQL template registry.

The assistant never writes SQL. It selects a template by id and supplies parameter
values that must be in an allowlist read from the data. Queries run on a read-only
connection with an authorizer that only permits reads.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .models import SQLEvidence
from .text_utils import stem_set

_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")
_QUARTER_FULL = re.compile(r"\b(20\d\d)\s*[-/ ]?\s*q([1-4])\b|\bq([1-4])\s*[-/ ]?\s*(20\d\d)\b", re.IGNORECASE)
_QUARTER_SHORT = re.compile(r"\bq([1-4])\b", re.IGNORECASE)
_QUARTER_VALUE = re.compile(r"^20\d\d-Q[1-4]$")

# --------------------------------------------------------------------------- warehouse


def _coerce(values: list[str]) -> tuple[str, list[Any]]:
    try:
        return "INTEGER", [int(v) for v in values]
    except ValueError:
        pass
    try:
        return "REAL", [float(v) for v in values]
    except ValueError:
        return "TEXT", values


def build_warehouse(db_path: Path, csv_dir: Path) -> dict[str, int]:
    """Load every CSV in csv_dir into its own table (table name = file stem)."""
    files = sorted(csv_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {csv_dir}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    stats: dict[str, int] = {}
    try:
        for path in files:
            table = path.stem.lower()
            with open(path, newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                header = [h.strip().lower() for h in next(reader)]
                rows = [r for r in reader if r]
            for name in [table, *header]:
                if not _IDENT.match(name):
                    raise ValueError(f"{path.name}: invalid identifier {name!r}")
            columns = list(zip(*rows)) if rows else [[] for _ in header]
            typed = [_coerce(list(col)) for col in columns]
            ddl = ", ".join(f"{name} {kind}" for name, (kind, _) in zip(header, typed))
            conn.execute(f"DROP TABLE IF EXISTS {table}")
            conn.execute(f"CREATE TABLE {table} ({ddl})")
            placeholders = ", ".join("?" for _ in header)
            conn.executemany(f"INSERT INTO {table} VALUES ({placeholders})", list(zip(*(vals for _, vals in typed))))
            stats[table] = len(rows)
        conn.commit()
    finally:
        conn.close()
    return stats


# --------------------------------------------------------------------------- templates


@dataclass
class Param:
    name: str
    kind: str  # quarter | enum
    column: str
    allowed: list[str] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)


@dataclass
class Template:
    id: str
    version: int
    title: str
    keywords: list[str]
    params: list[Param]
    sql: str
    row_text: str

    def keyword_hits(self, question: str) -> list[str]:
        q_stems = stem_set(question)
        return [k for k in self.keywords if (ks := stem_set(k)) and ks <= q_stems]


def _read_only_authorizer(action: int, *_args: Any) -> int:
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


class TemplateRegistry:
    def __init__(self, templates_path: Path, warehouse_path: Path):
        if not warehouse_path.exists():
            raise FileNotFoundError(f"Warehouse not found at {warehouse_path}; run `km ingest` first")
        self.conn = sqlite3.connect(f"{warehouse_path.resolve().as_uri()}?mode=ro", uri=True)
        spec = yaml.safe_load(templates_path.read_text(encoding="utf-8"))
        self.templates: dict[str, Template] = {}
        for raw in spec["templates"]:
            params = []
            for name, cfg in (raw.get("params") or {}).items():
                table, _, column = cfg["column"].partition(".")
                if not (_IDENT.match(name) and _IDENT.match(table) and _IDENT.match(column)):
                    raise ValueError(f"template {raw['id']}: bad identifier in param {name}")
                # Allowlist comes from the data itself (control-plane config, not user input).
                allowed = [str(r[0]) for r in self.conn.execute(f"SELECT DISTINCT {column} FROM {table} ORDER BY 1")]
                if cfg["kind"] not in ("quarter", "enum"):
                    raise ValueError(f"template {raw['id']}: unknown param kind {cfg['kind']}")
                aliases = {str(k).lower(): str(v) for k, v in (cfg.get("aliases") or {}).items()}
                params.append(Param(name, cfg["kind"], cfg["column"], allowed, aliases))
            self.templates[raw["id"]] = Template(
                id=raw["id"],
                version=int(raw["version"]),
                title=raw["title"],
                keywords=list(raw["keywords"]),
                params=params,
                sql=raw["sql"],
                row_text=raw["row_text"],
            )
        self.conn.set_authorizer(_read_only_authorizer)

    # ------------------------------------------------------------------ selection

    def best_match(self, question: str) -> tuple[Template | None, list[str]]:
        best, best_hits = None, []
        for template in self.templates.values():
            hits = template.keyword_hits(question)
            if len(hits) > len(best_hits):
                best, best_hits = template, hits
        return best, best_hits

    @staticmethod
    def mentions_quarter(question: str) -> bool:
        return bool(_QUARTER_FULL.search(question) or _QUARTER_SHORT.search(question)) or bool(
            re.search(r"\b(?:this|last|latest|most recent) quarter\b", question, re.IGNORECASE)
        )

    # ------------------------------------------------------------------ parameters

    def resolve_params(
        self, template: Template, question: str, proposed: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], list[str], list[str]]:
        """Return (params, assumptions, errors). Proposed values (e.g. from an LLM) are validated, never trusted."""
        proposed = proposed or {}
        params: dict[str, Any] = {}
        assumptions: list[str] = []
        errors: list[str] = []
        for p in template.params:
            if p.kind == "quarter":
                value, note, error = self._resolve_quarter(p, question, proposed.get(p.name))
            else:
                value, note, error = self._resolve_enum(p, question, proposed.get(p.name))
            params[p.name] = value
            if note:
                assumptions.append(note)
            if error:
                errors.append(error)
        return params, assumptions, errors

    def _resolve_quarter(self, p: Param, question: str, proposed: Any) -> tuple[str | None, str | None, str | None]:
        available = sorted(p.allowed)
        latest = available[-1] if available else None
        candidate = None
        if proposed:
            candidate = str(proposed).strip().upper()
            if not _QUARTER_VALUE.match(candidate):
                candidate = None
        if candidate is None:
            full = _QUARTER_FULL.search(question)
            short = _QUARTER_SHORT.search(question)
            if full:
                year, q = (full.group(1), full.group(2)) if full.group(1) else (full.group(4), full.group(3))
                candidate = f"{year}-Q{q}"
            elif short:
                matches = [a for a in available if a.endswith(f"Q{short.group(1)}")]
                if matches:
                    return matches[-1], f"Year not specified - used {matches[-1]}.", None
                return None, None, f"No data for Q{short.group(1)}; available quarters: {', '.join(available)}."
        if candidate is None:
            return latest, f"Quarter not specified - used the latest available quarter, {latest}.", None
        if candidate not in available:
            return None, None, f"No data for {candidate}; available quarters: {', '.join(available)}."
        return candidate, None, None

    def _resolve_enum(self, p: Param, question: str, proposed: Any) -> tuple[str | None, str | None, str | None]:
        by_lower = {a.lower(): a for a in p.allowed}
        if proposed:
            value = by_lower.get(str(proposed).strip().lower()) or by_lower.get(p.aliases.get(str(proposed).strip().lower(), "").lower())
            if value:
                return value, None, None
            # An unknown proposed value is ignored, not passed to SQL.
        q = question.lower()
        found = {a for a in p.allowed if re.search(rf"\b{re.escape(a.lower())}\b", q)}
        found |= {v for alias, v in p.aliases.items() if re.search(rf"\b{re.escape(alias)}\b", q) and v in p.allowed}
        if len(found) == 1:
            return found.pop(), None, None
        if len(found) > 1:
            return None, f"Several {p.name.replace('_', ' ')} values mentioned - showing all.", None
        return None, None, None

    # ------------------------------------------------------------------ execution

    def execute(self, template: Template, params: dict[str, Any], max_rows: int, evidence_id: str = "S1") -> SQLEvidence:
        evidence = SQLEvidence(
            id=evidence_id,
            template_id=template.id,
            template_version=template.version,
            title=template.title,
            params=dict(params),
            state="OK",
        )
        try:
            cursor = self.conn.execute(template.sql, params)
            evidence.columns = [d[0] for d in cursor.description]
            fetched = cursor.fetchmany(max_rows + 1)
        except sqlite3.Error as exc:
            evidence.state, evidence.error = "ERROR", type(exc).__name__  # no SQL text or schema in messages
            return evidence
        evidence.truncated = len(fetched) > max_rows
        evidence.rows = [list(r) for r in fetched[:max_rows]]
        if not evidence.rows:
            evidence.state = "NO_ROWS"
        evidence.row_texts = [template.row_text.format(**dict(zip(evidence.columns, row))) for row in evidence.rows]
        return evidence

    def close(self) -> None:
        self.conn.close()
