"""Tests for community detection, including the phantom-edge-target fix."""
from rme_graph.cluster.detector import CommunityDetector


def _seed_with_phantom(db):
    # Two real nodes connected to each other...
    db.upsert_node("py:a.py:function:a", "function", "a", "a.py", "python", 1, 5, "h", "def a(): b()")
    db.upsert_node("py:a.py:function:b", "function", "b", "a.py", "python", 6, 10, "h", "def b(): pass")
    db.upsert_edge("py:a.py:function:a", "py:a.py:function:b", "CALLS")
    # ...plus an edge to a PHANTOM target with no row in `nodes`
    # (mirrors IMPORTS -> python:module:os and INFERRED inheritance targets).
    db.upsert_edge("py:a.py:function:a", "python:module:os", "IMPORTS")
    db.commit()


def test_detect_ignores_phantom_edge_targets(tmp_db):
    """Clustering must not crash on edges whose targets aren't real nodes,
    and must not persist phantom IDs into node_communities (FK to nodes)."""
    _seed_with_phantom(tmp_db)

    detector = CommunityDetector(tmp_db)
    assignments = detector.detect()  # must not raise IntegrityError

    # Phantom target must never appear in the partition or the persisted table.
    assert "python:module:os" not in assignments
    rows = tmp_db.execute("SELECT node_id FROM node_communities").fetchall()
    persisted = {r["node_id"] for r in rows}
    assert "python:module:os" not in persisted
    # Real nodes are clustered.
    assert "py:a.py:function:a" in assignments
    assert "py:a.py:function:b" in assignments


def test_detect_empty_graph_returns_empty(tmp_db):
    detector = CommunityDetector(tmp_db)
    assert detector.detect() == {}
