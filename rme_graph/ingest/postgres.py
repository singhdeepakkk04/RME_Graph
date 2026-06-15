"""Live PostgreSQL schema ingestion.

Maps a database schema into the graph: each table becomes a `db_table` node and
each foreign key a REFERENCES edge. Table node IDs use the same
`db_table:<name>` scheme the code-level CRUD detector emits, so the real schema
*connects to* the code that reads/writes those tables.

The pure mapping (`schema_to_graph`) is unit-tested with canned data; the live
connection (`ingest_postgres`) requires the optional `psycopg` package.
"""

from __future__ import annotations

from typing import List, Tuple

from rme_graph.extraction.languages.base import ExtractedNode, ExtractedEdge
from rme_graph.storage.db import Database


def _table_id(table: str) -> str:
    return f"db_table:{table.lower()}"


def schema_to_graph(
    tables: List[str],
    foreign_keys: List[Tuple[str, str]],
) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
    """Pure mapping: (table names, [(src_table, tgt_table)]) -> (nodes, edges)."""
    nodes: List[ExtractedNode] = []
    edges: List[ExtractedEdge] = []

    for table in tables:
        nodes.append(ExtractedNode(
            node_id=_table_id(table), kind="db_table", name=table,
            file_path="", language="sql", line_start=0, line_end=0,
            raw_source="", metadata={"source": "postgres"},
        ))

    for src, tgt in foreign_keys:
        edges.append(ExtractedEdge(
            source_id=_table_id(src), target_id=_table_id(tgt),
            kind="REFERENCES", confidence="EXTRACTED",
            metadata={"via": "foreign_key"},
        ))

    return nodes, edges


_TABLES_SQL = """
SELECT table_name FROM information_schema.tables
WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
  AND table_type = 'BASE TABLE'
"""

_FK_SQL = """
SELECT tc.table_name AS src, ccu.table_name AS tgt
FROM information_schema.table_constraints tc
JOIN information_schema.constraint_column_usage ccu
  ON tc.constraint_name = ccu.constraint_name
WHERE tc.constraint_type = 'FOREIGN KEY'
"""


def ingest_postgres(db: Database, dsn: str) -> dict:
    """Connect to PostgreSQL via psycopg, map the schema, and persist it."""
    try:
        import psycopg  # type: ignore
    except ImportError:
        try:
            import psycopg2 as psycopg  # type: ignore
        except ImportError:
            raise RuntimeError(
                "PostgreSQL support needs the 'psycopg' (or 'psycopg2') package. "
                "Install with: pip install psycopg[binary]"
            )

    with psycopg.connect(dsn) as conn:
        cur = conn.cursor()
        cur.execute(_TABLES_SQL)
        tables = [r[0] for r in cur.fetchall()]
        cur.execute(_FK_SQL)
        fks = [(r[0], r[1]) for r in cur.fetchall()]

    nodes, edges = schema_to_graph(tables, fks)
    for n in nodes:
        db.upsert_node(node_id=n.id, kind=n.kind, name=n.name, file_path=n.file_path,
                       language=n.language, line_start=n.line_start, line_end=n.line_end,
                       content_hash="", raw_source=n.raw_source, metadata=n.metadata)
    for e in edges:
        db.upsert_edge(source_id=e.source_id, target_id=e.target_id, kind=e.kind,
                       weight=e.weight, metadata=e.metadata, confidence=e.confidence)
    db.commit()
    return {"tables": len(nodes), "foreign_keys": len(edges)}
