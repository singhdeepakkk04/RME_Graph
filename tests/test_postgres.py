"""Tests for the PostgreSQL schema -> graph mapping (pure, no live DB)."""
from rme_graph.ingest.postgres import schema_to_graph, _table_id


def test_table_id_matches_crud_scheme():
    # Must match the code-level CRUD detector's id scheme so they connect.
    assert _table_id("Users") == "db_table:users"


def test_schema_to_graph_tables_and_fks():
    tables = ["users", "orders", "products"]
    fks = [("orders", "users"), ("orders", "products")]
    nodes, edges = schema_to_graph(tables, fks)

    assert {n.id for n in nodes} == {"db_table:users", "db_table:orders", "db_table:products"}
    assert all(n.kind == "db_table" for n in nodes)

    ref = {(e.source_id, e.target_id) for e in edges if e.kind == "REFERENCES"}
    assert ("db_table:orders", "db_table:users") in ref
    assert ("db_table:orders", "db_table:products") in ref


def test_schema_to_graph_empty():
    nodes, edges = schema_to_graph([], [])
    assert nodes == [] and edges == []


def test_schema_persists_and_links_to_crud(tmp_db):
    # A code function does a db_read on 'users' (existing CRUD convention).
    tmp_db.upsert_node("py:a.py:function:get_user", "function", "get_user", "a.py",
                       "python", 1, 5, "h", "")
    tmp_db.upsert_node("db_table:users", "db_table", "users", "", "sql", 0, 0, "h", "")
    tmp_db.upsert_edge("py:a.py:function:get_user", "db_table:users", "db_read")
    tmp_db.commit()

    # Now persist a schema mapping; the FK edge attaches to the same users node.
    nodes, edges = schema_to_graph(["users", "orders"], [("orders", "users")])
    for n in nodes:
        tmp_db.upsert_node(n.id, n.kind, n.name, n.file_path, n.language,
                           n.line_start, n.line_end, "h", n.raw_source, n.metadata)
    for e in edges:
        tmp_db.upsert_edge(e.source_id, e.target_id, e.kind, e.weight, e.metadata, e.confidence)
    tmp_db.commit()

    # The code CRUD edge and the schema FK edge now share db_table:users.
    incoming = tmp_db.execute(
        "SELECT COUNT(*) FROM edges WHERE target_id='db_table:users'").fetchone()[0]
    assert incoming == 2  # db_read (from code) + REFERENCES (from FK)
