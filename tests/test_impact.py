"""Tests for ImpactScorer — BFS traversal and co-change signal."""
import pytest
from pathlib import Path
from rme_graph.impact.traversal import ImpactScorer


def _build_graph(db):
    """Insert a small deterministic graph:
        file_a.py → func_a → func_b (in file_b.py) → func_c (in file_c.py)
    """
    nodes = [
        ("node:file_a", "file",     "file_a.py", "file_a.py", "python", 1, 10),
        ("node:func_a", "function", "func_a",    "file_a.py", "python", 2, 8),
        ("node:func_b", "function", "func_b",    "file_b.py", "python", 1, 5),
        ("node:func_c", "function", "func_c",    "file_c.py", "python", 1, 3),
    ]
    for nid, kind, name, fp, lang, ls, le in nodes:
        db.upsert_node(nid, kind, name, fp, lang, ls, le, "hash", "", {})

    edges = [
        ("node:file_a", "node:func_a", "CONTAINS"),
        ("node:func_a", "node:func_b", "CALLS"),
        ("node:func_b", "node:func_c", "CALLS"),
    ]
    for src, tgt, kind in edges:
        db.upsert_edge(src, tgt, kind)

    db.commit()


def test_direct_neighbor_is_highest_score(tmp_db):
    _build_graph(tmp_db)
    # hub_percentile=100 disables hub suppression so all nodes are scored.
    # With only 4 nodes the default p99 threshold incorrectly marks mid-graph
    # nodes as hubs — that behaviour is tested separately.
    scorer = ImpactScorer(tmp_db, max_depth=3, hub_percentile=100)
    report = scorer.analyze_impact(["file_a.py"])

    impacted_names = {r['name']: r['score'] for r in report['impacted']}
    assert 'func_b' in impacted_names
    assert 'func_c' in impacted_names
    # depth-1 node (func_b) scores higher than depth-2 node (func_c)
    assert impacted_names['func_b'] >= impacted_names['func_c']


def test_max_depth_limits_results(tmp_db):
    _build_graph(tmp_db)
    scorer = ImpactScorer(tmp_db, max_depth=1)
    report = scorer.analyze_impact(["file_a.py"])

    names = {r['name'] for r in report['impacted']}
    # func_c is 3 hops away — should be excluded at depth=1
    assert 'func_c' not in names


def test_unreachable_file_returns_empty(tmp_db):
    _build_graph(tmp_db)
    scorer = ImpactScorer(tmp_db, max_depth=3)
    report = scorer.analyze_impact(["nonexistent.py"])
    assert report['impacted'] == []


def test_cochange_signal_boosts_score(tmp_db):
    _build_graph(tmp_db)

    # Inject a co-change score: file_a.py ↔ file_c.py changes together often
    tmp_db.execute(
        "INSERT INTO co_change_scores (file_a, file_b, raw_count, conditional_score) VALUES (?,?,?,?)",
        ("file_a.py", "file_c.py", 10, 0.9)
    )
    tmp_db.commit()

    scorer = ImpactScorer(tmp_db, max_depth=3)
    report = scorer.analyze_impact(["file_a.py"])

    scores = {r['name']: r['score'] for r in report['impacted']}
    # func_c lives in file_c.py which co-changes with file_a.py → boosted score
    assert scores.get('func_c', 0) > 0.4  # co-change boost of 0.9 * 0.5 = 0.45


def test_result_is_sorted_by_score_descending(tmp_db):
    _build_graph(tmp_db)
    scorer = ImpactScorer(tmp_db, max_depth=3)
    report = scorer.analyze_impact(["file_a.py"])

    scores = [r['score'] for r in report['impacted']]
    assert scores == sorted(scores, reverse=True)


def test_confidence_labels(tmp_db):
    _build_graph(tmp_db)
    scorer = ImpactScorer(tmp_db, max_depth=3)
    report = scorer.analyze_impact(["file_a.py"])

    for item in report['impacted']:
        assert item['confidence'] in ('HIGH', 'MEDIUM', 'LOW')
