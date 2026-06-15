"""Tests for the read-only graph analysis helpers and their MCP tools."""
import json
import pytest

from rme_graph import analysis
from rme_graph.mcp.server import McpServer


def call(server, method, params=None, req_id=1):
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
    return server._handle_line(json.dumps(payload))


def _seed(db):
    # file -> login -> validate ; logout isolated-ish ; a test calls login
    db.upsert_node("py:auth.py:file", "file", "auth.py", "src/auth.py", "python", 1, 50, "h", "")
    db.upsert_node("py:auth.py:function:login", "function", "login", "src/auth.py", "python", 1, 10, "h", "def login(): validate()")
    db.upsert_node("py:auth.py:function:validate", "function", "validate", "src/auth.py", "python", 11, 20, "h", "def validate(): pass")
    db.upsert_node("py:auth.py:function:logout", "function", "logout", "src/auth.py", "python", 21, 30, "h", "def logout(): pass")
    db.upsert_node("py:test_auth.py:function:test_login", "function", "test_login", "tests/test_auth.py", "python", 1, 5, "h", "")
    db.upsert_edge("py:auth.py:file", "py:auth.py:function:login", "CONTAINS")
    db.upsert_edge("py:auth.py:file", "py:auth.py:function:validate", "CONTAINS")
    db.upsert_edge("py:auth.py:function:login", "py:auth.py:function:validate", "CALLS")
    db.upsert_edge("py:test_auth.py:function:test_login", "py:auth.py:function:login", "CALLS", confidence="INFERRED")
    db.commit()


# ── graph_stats ───────────────────────────────────────────────────────────────

def test_graph_stats_counts(tmp_db):
    _seed(tmp_db)
    s = analysis.graph_stats(tmp_db)
    assert s["total_nodes"] == 5
    assert s["total_edges"] == 4
    assert s["files"] == 1
    assert "python" in s["languages"]
    assert s["nodes_by_kind"]["function"] == 4
    assert s["edges_by_kind"]["CALLS"] == 2
    assert s["edge_confidence"]["INFERRED"] == 1


def test_graph_stats_empty_db(tmp_db):
    s = analysis.graph_stats(tmp_db)
    assert s["total_nodes"] == 0
    assert s["total_edges"] == 0
    assert s["communities"] == 0


# ── god_nodes (degree fallback when no node_stats) ────────────────────────────

def test_god_nodes_degree_fallback(tmp_db):
    _seed(tmp_db)
    rows = analysis.god_nodes(tmp_db, limit=3)
    assert rows
    # login (degree 3: contained, calls validate, called by test) ranks at top
    assert rows[0]["name"] in {"login", "validate"}
    assert all("degree" in r for r in rows)


# ── neighbors ─────────────────────────────────────────────────────────────────

def test_neighbors_out_in_and_filter(tmp_db):
    _seed(tmp_db)
    res = analysis.neighbors(tmp_db, "py:auth.py:function:login")
    out_targets = {e["id"] for e in res["outgoing"]}
    in_sources = {e["id"] for e in res["incoming"]}
    assert "py:auth.py:function:validate" in out_targets   # login CALLS validate
    assert "py:test_auth.py:function:test_login" in in_sources  # test CALLS login
    assert "py:auth.py:file" in in_sources                 # file CONTAINS login

    only_calls = analysis.neighbors(tmp_db, "py:auth.py:function:login",
                                    relation="CALLS", direction="out")
    assert only_calls["outgoing"]
    assert all(e["kind"] == "CALLS" for e in only_calls["outgoing"])


# ── resolve_node + shortest_path ──────────────────────────────────────────────

def test_resolve_prefers_function_over_file(tmp_db):
    _seed(tmp_db)
    node = analysis.resolve_node(tmp_db, "login")
    assert node["kind"] == "function"


def test_shortest_path_found(tmp_db):
    _seed(tmp_db)
    res = analysis.shortest_path(tmp_db, "test_login", "validate")
    assert "error" not in res or res.get("path")
    assert res["hops"] == 2  # test_login -> login -> validate
    kinds = [s["kind"] for s in res["path"]]
    assert kinds == ["CALLS", "CALLS"]


def test_shortest_path_same_node_errors(tmp_db):
    _seed(tmp_db)
    res = analysis.shortest_path(tmp_db, "login", "login")
    assert "error" in res


def test_shortest_path_unresolved(tmp_db):
    _seed(tmp_db)
    res = analysis.shortest_path(tmp_db, "nonexistent_xyz", "login")
    assert "error" in res


def test_shortest_path_no_path(tmp_db):
    _seed(tmp_db)
    # logout has no edges at all -> unreachable from login
    res = analysis.shortest_path(tmp_db, "login", "logout")
    assert "error" in res


# ── community_members ─────────────────────────────────────────────────────────

def test_community_members(tmp_db):
    _seed(tmp_db)
    tmp_db.execute(
        "INSERT INTO node_communities (node_id, community_id) VALUES (?, ?)",
        ("py:auth.py:function:login", 0),
    )
    tmp_db.execute(
        "INSERT INTO node_communities (node_id, community_id) VALUES (?, ?)",
        ("py:auth.py:function:validate", 0),
    )
    tmp_db.commit()
    members = analysis.community_members(tmp_db, 0)
    names = {m["name"] for m in members}
    assert names == {"login", "validate"}


# ── MCP tool wiring ───────────────────────────────────────────────────────────

def test_mcp_god_nodes_tool(tmp_db):
    _seed(tmp_db)
    server = McpServer(tmp_db)
    res = call(server, "tools/call", {"name": "god_nodes", "arguments": {"limit": 5}})
    text = res["result"]["content"][0]["text"]
    assert "God nodes" in text


def test_mcp_graph_stats_tool(tmp_db):
    _seed(tmp_db)
    server = McpServer(tmp_db)
    res = call(server, "tools/call", {"name": "graph_stats", "arguments": {}})
    text = res["result"]["content"][0]["text"]
    assert "Nodes:" in text and "Edges:" in text


def test_mcp_get_neighbors_tool(tmp_db):
    _seed(tmp_db)
    server = McpServer(tmp_db)
    res = call(server, "tools/call",
               {"name": "get_neighbors", "arguments": {"node_id": "py:auth.py:function:login"}})
    text = res["result"]["content"][0]["text"]
    assert "validate" in text


def test_mcp_shortest_path_tool(tmp_db):
    _seed(tmp_db)
    server = McpServer(tmp_db)
    res = call(server, "tools/call",
               {"name": "shortest_path",
                "arguments": {"source": "test_login", "target": "validate"}})
    text = res["result"]["content"][0]["text"]
    assert "Shortest path" in text


def test_mcp_get_neighbors_requires_node_id(tmp_db):
    server = McpServer(tmp_db)
    res = call(server, "tools/call", {"name": "get_neighbors", "arguments": {}})
    assert res["error"]["code"] == -32602
