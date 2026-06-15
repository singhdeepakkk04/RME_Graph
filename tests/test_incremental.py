"""Tests for incremental deletion pruning (remove_file / prune_deleted_files)."""
from pathlib import Path

from rme_graph.extraction.coordinator import ExtractionCoordinator


def _seed_file_nodes(db):
    # A file with one function, plus cascade-linked rows, plus an external caller.
    db.upsert_node("py:gone.py:file", "file", "gone.py", "gone.py", "python", 1, 9, "h", "")
    db.upsert_node("py:gone.py:function:doomed", "function", "doomed", "gone.py", "python", 1, 5, "h", "")
    db.upsert_node("py:keep.py:function:caller", "function", "caller", "keep.py", "python", 1, 5, "h", "")
    db.upsert_edge("py:gone.py:file", "py:gone.py:function:doomed", "CONTAINS")
    db.upsert_edge("py:keep.py:function:caller", "py:gone.py:function:doomed", "CALLS")
    # Cascade-linked auxiliary rows.
    db.execute("INSERT INTO semantic_cache (node_id, content_hash, domain) VALUES (?, ?, ?)",
               ("py:gone.py:function:doomed", "h", "Test"))
    db.execute("INSERT INTO node_communities (node_id, community_id) VALUES (?, ?)",
               ("py:gone.py:function:doomed", 1))
    db.execute("INSERT INTO file_manifest (path, content_hash) VALUES (?, ?)",
               ("gone.py", "h"))
    db.commit()


def test_remove_file_deletes_nodes_edges_and_cascades(tmp_db, tmp_path):
    _seed_file_nodes(tmp_db)
    coord = ExtractionCoordinator(tmp_path, tmp_db)

    removed = coord.remove_file("gone.py")
    assert removed is True

    # Nodes for the file are gone; the other file's node survives.
    nodes = {r["id"] for r in tmp_db.execute("SELECT id FROM nodes").fetchall()}
    assert "py:gone.py:function:doomed" not in nodes
    assert "py:gone.py:file" not in nodes
    assert "py:keep.py:function:caller" in nodes

    # The cross-file edge into the deleted node is removed (no FK cascade exists).
    edges = tmp_db.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
    assert edges == 0

    # Cascade-linked rows are gone.
    assert tmp_db.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0] == 0
    assert tmp_db.execute("SELECT COUNT(*) FROM node_communities").fetchone()[0] == 0
    assert tmp_db.execute("SELECT COUNT(*) FROM file_manifest WHERE path='gone.py'").fetchone()[0] == 0


def test_remove_file_noop_when_absent(tmp_db, tmp_path):
    coord = ExtractionCoordinator(tmp_path, tmp_db)
    assert coord.remove_file("never_existed.py") is False


def test_prune_deleted_files_end_to_end(tmp_db, tmp_path):
    # Index a real file, then delete it from disk and prune.
    src = tmp_path / "mod.py"
    src.write_text("def alpha():\n    return beta()\n\ndef beta():\n    return 1\n")
    coord = ExtractionCoordinator(tmp_path, tmp_db)
    coord.index_repository(force=True)

    assert tmp_db.execute(
        "SELECT COUNT(*) FROM nodes WHERE file_path='mod.py'"
    ).fetchone()[0] > 0

    src.unlink()
    pruned = coord.prune_deleted_files()
    assert pruned == 1
    assert tmp_db.execute(
        "SELECT COUNT(*) FROM nodes WHERE file_path='mod.py'"
    ).fetchone()[0] == 0


def test_prune_keeps_existing_files(tmp_db, tmp_path):
    src = tmp_path / "stay.py"
    src.write_text("def stay():\n    return 1\n")
    coord = ExtractionCoordinator(tmp_path, tmp_db)
    coord.index_repository(force=True)

    pruned = coord.prune_deleted_files()
    assert pruned == 0
    assert tmp_db.execute(
        "SELECT COUNT(*) FROM nodes WHERE file_path='stay.py'"
    ).fetchone()[0] > 0
