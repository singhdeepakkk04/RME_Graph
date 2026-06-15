"""Tests for the MCP server — JSON-RPC 2.0 protocol compliance and tool results."""
import json
import pytest
from rme_graph.mcp.server import McpServer


def call(server: McpServer, method: str, params: dict = None, req_id=1) -> dict:
    """Send a JSON-RPC 2.0 request and return the parsed response dict."""
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
    return server._handle_line(json.dumps(payload))


def _seed_graph(db):
    db.upsert_node("auth:func:login", "function", "login", "src/auth.py", "python", 1, 20, "h1", "def login(): pass")
    db.upsert_node("auth:file",       "file",     "auth.py", "src/auth.py", "python", 1, 50, "h2", "")
    db.upsert_node("test:func:test_login", "function", "test_login", "tests/test_auth.py", "python", 1, 10, "h3", "")
    db.upsert_edge("auth:file", "auth:func:login", "CONTAINS")
    db.upsert_edge("test:func:test_login", "auth:func:login", "CALLS")
    db.commit()


# ── JSON-RPC protocol ─────────────────────────────────────────────────────────

def test_parse_error_on_invalid_json(tmp_db):
    server = McpServer(tmp_db)
    result = server._handle_line("not valid json {{")
    assert result['error']['code'] == -32700

def test_invalid_request_on_non_object(tmp_db):
    server = McpServer(tmp_db)
    result = server._handle_line('"just a string"')
    assert result['error']['code'] == -32600

def test_method_not_found(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "unknown/method")
    assert result['error']['code'] == -32601

def test_initialize_returns_protocol_version(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "initialize")
    assert result['result']['protocolVersion'] == "2024-11-05"
    assert 'tools' in result['result']['capabilities']
    assert result['result']['serverInfo']['name'] == "rme"

def test_tools_list_returns_all_tools(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "tools/list")
    tool_names = {t['name'] for t in result['result']['tools']}
    # Original core tools must always be present (stable contract).
    assert {'query_graph', 'get_impact', 'get_co_change', 'get_tests', 'get_node'} <= tool_names
    # Graph-analysis tools added in the Tier-1 expansion.
    assert {'god_nodes', 'graph_stats', 'get_community', 'get_neighbors', 'shortest_path'} <= tool_names

def test_response_preserves_request_id(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "initialize", req_id=42)
    assert result['id'] == 42

def test_notification_returns_none(tmp_db):
    server = McpServer(tmp_db)
    payload = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
    result = server._handle_line(payload)
    # Notifications have no id and the result value should be None
    assert result['result'] is None


# ── Tool: query_graph ─────────────────────────────────────────────────────────

def test_query_graph_finds_seeded_node(tmp_db):
    _seed_graph(tmp_db)
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {"name": "query_graph", "arguments": {"question": "login"}})
    text = result['result']['content'][0]['text']
    assert 'login' in text.lower()

def test_query_graph_no_results_message(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {"name": "query_graph", "arguments": {"question": "zzznomatch"}})
    text = result['result']['content'][0]['text']
    assert 'no results' in text.lower()

def test_query_graph_missing_question_is_error(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {"name": "query_graph", "arguments": {}})
    assert result['error']['code'] == -32602


# ── Tool: get_impact ──────────────────────────────────────────────────────────

def test_get_impact_returns_text(tmp_db):
    _seed_graph(tmp_db)
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {
        "name": "get_impact",
        "arguments": {"file_paths": ["src/auth.py"]}
    })
    assert 'content' in result['result']

def test_get_impact_missing_param_is_error(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {"name": "get_impact", "arguments": {}})
    assert result['error']['code'] == -32602


# ── Tool: get_tests ───────────────────────────────────────────────────────────

def test_get_tests_finds_test_file(tmp_db):
    _seed_graph(tmp_db)
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {
        "name": "get_tests",
        "arguments": {"file_path": "src/auth.py"}
    })
    text = result['result']['content'][0]['text']
    assert 'test_auth.py' in text

def test_get_tests_missing_param_is_error(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {"name": "get_tests", "arguments": {}})
    assert result['error']['code'] == -32602


# ── Tool: get_node ────────────────────────────────────────────────────────────

def test_get_node_returns_details(tmp_db):
    _seed_graph(tmp_db)
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {
        "name": "get_node",
        "arguments": {"node_id": "auth:func:login"}
    })
    text = result['result']['content'][0]['text']
    assert 'login' in text
    assert 'function' in text

def test_get_node_not_found(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {
        "name": "get_node",
        "arguments": {"node_id": "no:such:node"}
    })
    text = result['result']['content'][0]['text']
    assert 'not found' in text.lower()


# ── Tool: get_co_change ───────────────────────────────────────────────────────

def test_get_co_change_no_data_message(tmp_db):
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {
        "name": "get_co_change",
        "arguments": {"file_path": "src/auth.py"}
    })
    text = result['result']['content'][0]['text']
    assert 'no co-change' in text.lower()

def test_get_co_change_returns_partner(tmp_db):
    _seed_graph(tmp_db)
    tmp_db.execute(
        "INSERT INTO co_change_scores (file_a, file_b, raw_count, conditional_score) VALUES (?,?,?,?)",
        ("src/auth.py", "src/utils.py", 5, 0.75)
    )
    tmp_db.commit()
    server = McpServer(tmp_db)
    result = call(server, "tools/call", {
        "name": "get_co_change",
        "arguments": {"file_path": "src/auth.py"}
    })
    text = result['result']['content'][0]['text']
    assert 'utils.py' in text
    assert '0.750' in text
