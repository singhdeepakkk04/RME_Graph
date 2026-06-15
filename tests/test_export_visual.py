"""Tests for SVG and Obsidian Canvas exports."""
import json

from rme_graph.export.svg import export_svg
from rme_graph.export.canvas import export_canvas
from rme_graph.export._layout import build_layout, community_color


def _seed(db):
    for i in range(6):
        db.upsert_node(f"py:m.py:function:f{i}", "function", f"f{i}", "m.py", "python",
                       i, i + 1, "h", f"def f{i}(): pass")
    for i in range(5):
        db.upsert_edge(f"py:m.py:function:f{i}", f"py:m.py:function:f{i+1}", "CALLS")
    db.execute("INSERT INTO node_communities (node_id, community_id) VALUES (?, ?)",
               ("py:m.py:function:f0", 0))
    db.commit()


def test_build_layout_normalized(tmp_db):
    _seed(tmp_db)
    nodes, edges = build_layout(tmp_db)
    assert len(nodes) == 6
    assert len(edges) == 5
    for n in nodes:
        assert 0.0 <= n["x"] <= 1.0
        assert 0.0 <= n["y"] <= 1.0


def test_build_layout_caps_nodes(tmp_db):
    _seed(tmp_db)
    nodes, _ = build_layout(tmp_db, max_nodes=3)
    assert len(nodes) == 3


def test_community_color():
    assert community_color(-1) == "#94a3b8"
    assert community_color(0).startswith("#")


def test_export_svg(tmp_db, tmp_path):
    _seed(tmp_db)
    out = tmp_path / "graph.svg"
    export_svg(tmp_db, out)
    text = out.read_text(encoding="utf-8")
    assert text.startswith("<svg")
    assert "<circle" in text
    assert "<line" in text
    assert text.rstrip().endswith("</svg>")


def test_export_svg_empty(tmp_db, tmp_path):
    out = tmp_path / "graph.svg"
    export_svg(tmp_db, out)
    text = out.read_text(encoding="utf-8")
    assert "<svg" in text
    assert "Empty graph" in text


def test_export_canvas(tmp_db, tmp_path):
    _seed(tmp_db)
    out = tmp_path / "graph.canvas"
    export_canvas(tmp_db, out)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["nodes"]) == 6
    assert len(data["edges"]) == 5
    node = data["nodes"][0]
    assert {"id", "type", "x", "y", "width", "height", "text"} <= set(node)
    assert node["type"] == "text"


def test_export_canvas_empty(tmp_db, tmp_path):
    out = tmp_path / "graph.canvas"
    export_canvas(tmp_db, out)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == {"nodes": [], "edges": []}


def test_neo4j_push_without_driver_raises(tmp_db, monkeypatch):
    import sys
    import pytest
    from rme_graph.export.neo4j import push_neo4j
    # Simulate the neo4j driver not being installed.
    monkeypatch.setitem(sys.modules, "neo4j", None)
    with pytest.raises(RuntimeError):
        push_neo4j(tmp_db, "bolt://localhost:7687", "neo4j", "pw")


def test_neo4j_push_uses_bound_parameters(tmp_db, monkeypatch):
    """push_neo4j must pass values as keyword parameters to session.run, not
    embed them into Cypher text.  Semicolons in property values must not break
    the push (which the old split-on-semicolon approach would have done)."""
    import sys, types
    from rme_graph.export.neo4j import push_neo4j

    # Seed a node whose name contains a semicolon — old approach would split it.
    tmp_db.upsert_node(
        "py:m.py:function:fn", "function", "fn; DROP TABLE nodes;--",
        "m.py", "python", 1, 5, "h", "def fn(): pass",
    )
    tmp_db.commit()

    run_calls = []

    class _FakeSession:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def run(self, query, **kwargs):
            run_calls.append({"query": query, "kwargs": kwargs})

    class _FakeDriver:
        def session(self): return _FakeSession()
        def close(self): pass

    class _FakeGraphDatabase:
        @staticmethod
        def driver(uri, auth): return _FakeDriver()

    fake_neo4j = types.ModuleType("neo4j")
    fake_neo4j.GraphDatabase = _FakeGraphDatabase
    monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)

    result = push_neo4j(tmp_db, "bolt://localhost:7687", "neo4j", "pw")

    # At least constraint + node were pushed.
    assert result["statements"] >= 2

    # The semicolon-containing name was passed as a bound kwarg, not in Cypher text.
    node_call = next(
        (c for c in run_calls if "rme_id" in c.get("kwargs", {})), None
    )
    assert node_call is not None
    assert node_call["kwargs"]["name"] == "fn; DROP TABLE nodes;--"
