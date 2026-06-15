"""Tests for near-duplicate node merging."""
from rme_graph import dedup


def test_normalize():
    assert dedup.normalize("User Auth") == "userauth"
    assert dedup.normalize("user_auth") == "userauth"
    assert dedup.normalize("Authentication!") == "authentication"


def test_entropy_gate_filters_degenerate():
    # Low-entropy normalized names are excluded from grouping.
    groups = dedup.find_groups([("a", "aaaa"), ("b", "aaab")], min_entropy=1.5)
    assert groups == []


def test_variants_not_merged():
    groups = dedup.find_groups([("a", "ServiceV1"), ("b", "ServiceV2")], threshold=0.8)
    assert groups == []


def test_find_groups_merges_similar():
    items = [("c1", "User Auth"), ("c2", "user_auth"), ("c3", "Payments")]
    groups = dedup.find_groups(items, threshold=0.85)
    assert len(groups) == 1
    assert set(groups[0]) == {"c1", "c2"}


def _seed_concepts(db):
    for cid, name in [("concept:user_auth", "User Auth"),
                      ("concept:userauth", "userauth"),
                      ("concept:payments", "Payments")]:
        db.upsert_node(cid, "concept", name, "", "concept", 0, 0, "h", "")
    # A code node related to both auth concepts.
    db.upsert_node("py:a.py:function:login", "function", "login", "a.py", "python", 1, 5, "h", "")
    db.upsert_edge("py:a.py:function:login", "concept:user_auth", "RELATES_TO")
    db.upsert_edge("py:a.py:function:login", "concept:userauth", "RELATES_TO")
    db.commit()


def test_dedup_merges_concepts_and_repoints_edges(tmp_db):
    _seed_concepts(tmp_db)
    result = dedup.dedup(tmp_db, kinds=("concept",), threshold=0.85)
    assert result["removed"] == 1

    # Only two concept nodes remain (the two auth ones collapsed).
    remaining = tmp_db.execute(
        "SELECT COUNT(*) FROM nodes WHERE kind='concept'").fetchone()[0]
    assert remaining == 2

    # The login node still relates to a surviving auth concept.
    rel = tmp_db.execute(
        "SELECT COUNT(*) FROM edges WHERE source_id='py:a.py:function:login' "
        "AND kind='RELATES_TO'").fetchone()[0]
    assert rel >= 1


def test_dedup_leaves_distinct_concepts(tmp_db):
    tmp_db.upsert_node("concept:auth", "concept", "Authentication", "", "concept", 0, 0, "h", "")
    tmp_db.upsert_node("concept:pay", "concept", "Payments", "", "concept", 0, 0, "h", "")
    tmp_db.commit()
    result = dedup.dedup(tmp_db, kinds=("concept",))
    assert result["removed"] == 0
