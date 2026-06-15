"""Tests for PR triage enrichment (pure logic with canned gh data)."""
from datetime import datetime, timezone, timedelta

from rme_graph import pr as prmod


def _iso_days_ago(n):
    return (datetime.now(timezone.utc) - timedelta(days=n)).isoformat()


def _seed(db):
    db.upsert_node("py:auth.py:file", "file", "auth.py", "src/auth.py", "python", 1, 20, "h", "")
    db.upsert_node("py:auth.py:function:login", "function", "login", "src/auth.py", "python", 1, 10, "h", "")
    # A caller in a *different* file gives auth.py a downstream blast radius.
    db.upsert_node("py:api.py:function:handler", "function", "handler", "src/api.py", "python", 1, 10, "h", "")
    db.upsert_edge("py:auth.py:file", "py:auth.py:function:login", "CONTAINS")
    db.upsert_edge("py:api.py:function:handler", "py:auth.py:function:login", "CALLS")
    db.execute("INSERT INTO node_communities (node_id, community_id) VALUES (?, ?)",
               ("py:api.py:function:handler", 2))
    db.commit()


def test_classify_statuses(tmp_db):
    prs = [
        {"number": 1, "title": "draft", "isDraft": True, "updatedAt": _iso_days_ago(1),
         "baseRefName": "main", "files": []},
        {"number": 2, "title": "changes", "reviewDecision": "CHANGES_REQUESTED",
         "updatedAt": _iso_days_ago(1), "baseRefName": "main", "files": []},
        {"number": 3, "title": "ci fail", "statusCheckRollup": [{"conclusion": "FAILURE"}],
         "updatedAt": _iso_days_ago(1), "baseRefName": "main", "files": []},
        {"number": 4, "title": "approved", "reviewDecision": "APPROVED",
         "updatedAt": _iso_days_ago(1), "baseRefName": "main", "files": []},
        {"number": 5, "title": "stale", "updatedAt": _iso_days_ago(40),
         "baseRefName": "main", "files": []},
        {"number": 6, "title": "pending", "updatedAt": _iso_days_ago(1),
         "baseRefName": "main", "files": []},
        {"number": 7, "title": "wrong base", "updatedAt": _iso_days_ago(1),
         "baseRefName": "develop", "files": []},
    ]
    out = {p["number"]: p["status"] for p in prmod.enrich_prs(tmp_db, prs, base="main")}
    assert out[1] == "DRAFT"
    assert out[2] == "CHANGES-REQ"
    assert out[3] == "CI-FAIL"
    assert out[4] == "APPROVED"
    assert out[5] == "STALE"
    assert out[6] == "PENDING"
    assert out[7] == "WRONG-BASE"


def test_triage_sort_order(tmp_db):
    prs = [
        {"number": 1, "title": "approved", "reviewDecision": "APPROVED",
         "updatedAt": _iso_days_ago(1), "files": []},
        {"number": 2, "title": "ci fail", "statusCheckRollup": [{"conclusion": "FAILURE"}],
         "updatedAt": _iso_days_ago(1), "files": []},
    ]
    out = prmod.enrich_prs(tmp_db, prs, triage=True)
    # CI-FAIL must come before APPROVED in triage order.
    assert out[0]["status"] == "CI-FAIL"
    assert out[1]["status"] == "APPROVED"


def test_graph_impact_counts_nodes_and_communities(tmp_db):
    _seed(tmp_db)
    prs = [{
        "number": 10, "title": "touch auth", "updatedAt": _iso_days_ago(1),
        "baseRefName": "main",
        "files": [{"path": "src/auth.py"}],
    }]
    out = prmod.enrich_prs(tmp_db, prs)[0]
    assert out["files_changed"] == 1
    assert out["nodes_affected"] >= 1
    assert 2 in out["communities"]


def test_days_old_parsing():
    assert prmod._days_old(_iso_days_ago(5)) == 5
    assert prmod._days_old(None) == 0
    assert prmod._days_old("garbage") == 0
