"""Tests for the search_nodes() FTS5/LIKE query layer."""
import pytest
from pathlib import Path
from rme_graph.extraction.coordinator import ExtractionCoordinator


def _seed(db, name, kind, file_path, raw_source=""):
    node_id = f"{kind}:{file_path}:{name}"
    db.upsert_node(node_id, kind, name, file_path, "python", 1, 10, "hash", raw_source)
    db.commit()
    return node_id


def test_search_finds_by_name(tmp_db):
    _seed(tmp_db, "authenticate", "function", "src/auth.py")
    results = tmp_db.search_nodes("authenticate")
    names = [r['name'] for r in results]
    assert "authenticate" in names


def test_search_finds_partial_name(tmp_db):
    _seed(tmp_db, "authenticate_user", "function", "src/auth.py")
    results = tmp_db.search_nodes("auth")
    names = [r['name'] for r in results]
    assert "authenticate_user" in names


def test_search_finds_by_file_path(tmp_db):
    _seed(tmp_db, "connect", "function", "src/database.py")
    results = tmp_db.search_nodes("database")
    paths = [r['file_path'] for r in results]
    assert "src/database.py" in paths


def test_search_finds_by_raw_source(tmp_db):
    _seed(tmp_db, "process_payment", "function", "src/billing.py",
          raw_source="def process_payment(amount, card_token): ...")
    results = tmp_db.search_nodes("card_token")
    names = [r['name'] for r in results]
    assert "process_payment" in names


def test_search_returns_empty_for_no_match(tmp_db):
    _seed(tmp_db, "some_function", "function", "src/misc.py")
    results = tmp_db.search_nodes("zzznomatcheverxyz")
    assert results == []


def test_search_respects_limit(tmp_db):
    for i in range(20):
        _seed(tmp_db, f"func_{i}", "function", f"src/module_{i}.py")
    results = tmp_db.search_nodes("func", limit=5)
    assert len(results) <= 5


def test_search_result_has_required_fields(tmp_db):
    _seed(tmp_db, "my_func", "function", "src/x.py")
    results = tmp_db.search_nodes("my_func")
    assert len(results) > 0
    r = results[0]
    assert 'id' in r
    assert 'kind' in r
    assert 'name' in r
    assert 'file_path' in r
    assert 'line_start' in r


def test_search_works_after_full_indexing(tmp_db, mock_repo):
    """Integration: index a real repo then search it."""
    coord = ExtractionCoordinator(mock_repo, tmp_db, max_workers=1)
    coord.index_repository(force=True)

    results = tmp_db.search_nodes("UserManager")
    names = [r['name'] for r in results]
    assert "UserManager" in names

    results = tmp_db.search_nodes("authenticate")
    names = [r['name'] for r in results]
    assert "authenticate" in names
