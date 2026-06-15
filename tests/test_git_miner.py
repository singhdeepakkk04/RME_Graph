"""Tests for GitMiner — commit parsing and co-change score calculation."""
import json
import time
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from rme_graph.historical.git_miner import GitMiner

# Use recent timestamps so exponential decay (half-life 180d) keeps weights above
# the 0.1 threshold filter in _calculate_cochange.
_NOW = int(time.time())
_T1 = _NOW - 5 * 86400    # 5 days ago
_T2 = _NOW - 10 * 86400   # 10 days ago
_T3 = _NOW - 15 * 86400   # 15 days ago

FAKE_GIT_LOG = f"""\
COMMIT|abc123|{_T1}|Alice|fix auth bug
src/auth.py
src/utils.py

COMMIT|def456|{_T2}|Bob|add tests
tests/test_auth.py
src/auth.py

COMMIT|ghi789|{_T3}|Carol|refactor billing
src/billing.py
src/models.py
"""


def _make_miner(db, repo_root=None):
    root = repo_root or Path("/fake/repo")
    return GitMiner(root, db, history_days=365)


def _run_with_fake_log(db, log_output=FAKE_GIT_LOG, repo_root=None):
    miner = _make_miner(db, repo_root)
    mock_result = MagicMock()
    mock_result.stdout = log_output
    with patch("subprocess.run", return_value=mock_result):
        miner.mine_commits()


# ── Commit parsing ────────────────────────────────────────────────────────────

def test_commits_stored_in_db(tmp_db):
    _run_with_fake_log(tmp_db)
    cursor = tmp_db.execute("SELECT hash FROM git_commits ORDER BY hash")
    hashes = {row['hash'] for row in cursor.fetchall()}
    assert 'abc123' in hashes
    assert 'def456' in hashes
    assert 'ghi789' in hashes

def test_commit_files_stored_as_json(tmp_db):
    _run_with_fake_log(tmp_db)
    cursor = tmp_db.execute("SELECT files_changed FROM git_commits WHERE hash = 'abc123'")
    row = cursor.fetchone()
    files = json.loads(row['files_changed'])
    assert 'src/auth.py' in files
    assert 'src/utils.py' in files

def test_author_and_message_stored(tmp_db):
    _run_with_fake_log(tmp_db)
    cursor = tmp_db.execute("SELECT author, message FROM git_commits WHERE hash = 'abc123'")
    row = cursor.fetchone()
    assert row['author'] == 'Alice'
    assert 'auth' in row['message']


# ── Co-change score calculation ───────────────────────────────────────────────

def test_cochange_score_exists_for_frequent_pair(tmp_db):
    """auth.py and utils.py appear together in commit abc123 — should have a score."""
    _run_with_fake_log(tmp_db)
    cursor = tmp_db.execute('''
        SELECT conditional_score FROM co_change_scores
        WHERE (file_a = ? AND file_b = ?) OR (file_a = ? AND file_b = ?)
    ''', ('src/auth.py', 'src/utils.py', 'src/utils.py', 'src/auth.py'))
    row = cursor.fetchone()
    assert row is not None
    assert 0 < row['conditional_score'] <= 1.0

def test_cochange_score_auth_and_test_auth(tmp_db):
    """auth.py and test_auth.py appear together in def456."""
    _run_with_fake_log(tmp_db)
    cursor = tmp_db.execute('''
        SELECT conditional_score FROM co_change_scores
        WHERE (file_a = ? AND file_b = ?) OR (file_a = ? AND file_b = ?)
    ''', ('src/auth.py', 'tests/test_auth.py', 'tests/test_auth.py', 'src/auth.py'))
    row = cursor.fetchone()
    assert row is not None

def test_unrelated_files_have_no_score(tmp_db):
    """billing.py and auth.py never co-change — should have no score (or score below threshold)."""
    _run_with_fake_log(tmp_db)
    cursor = tmp_db.execute('''
        SELECT conditional_score FROM co_change_scores
        WHERE (file_a = ? AND file_b = ?) OR (file_a = ? AND file_b = ?)
    ''', ('src/billing.py', 'src/auth.py', 'src/auth.py', 'src/billing.py'))
    row = cursor.fetchone()
    # Either no row, or score below the 0.3 threshold filter
    assert row is None or row['conditional_score'] < 0.3

def test_idempotent_on_second_run(tmp_db):
    """Running mine_commits twice should not duplicate commits."""
    _run_with_fake_log(tmp_db)
    _run_with_fake_log(tmp_db)
    cursor = tmp_db.execute("SELECT COUNT(*) as cnt FROM git_commits")
    assert cursor.fetchone()['cnt'] == 3  # exactly 3 commits, not 6


# ── Error handling ────────────────────────────────────────────────────────────

def test_git_failure_does_not_raise(tmp_db):
    """If git log fails (not a git repo), mine_commits should print and return."""
    import subprocess
    miner = _make_miner(tmp_db)
    with patch("subprocess.run", side_effect=subprocess.CalledProcessError(128, "git")):
        miner.mine_commits()  # must not raise
    cursor = tmp_db.execute("SELECT COUNT(*) as cnt FROM git_commits")
    assert cursor.fetchone()['cnt'] == 0

def test_empty_log_produces_no_scores(tmp_db):
    _run_with_fake_log(tmp_db, log_output="")
    cursor = tmp_db.execute("SELECT COUNT(*) as cnt FROM co_change_scores")
    assert cursor.fetchone()['cnt'] == 0


# ── B1: mega-commit guard ─────────────────────────────────────────────────────

def test_mega_commit_is_skipped(tmp_db):
    """A commit touching > 50 files must not generate any co-change rows."""
    files = "\n".join(f"src/file{i}.py" for i in range(60))
    log = f"COMMIT|mega01|{_NOW - 86400}|Bot|initial import\n{files}\n"
    _run_with_fake_log(tmp_db, log_output=log)
    cnt = tmp_db.execute(
        "SELECT COUNT(*) FROM co_change_scores"
    ).fetchone()[0]
    assert cnt == 0, "Mega-commit should produce zero co-change pairs"


def test_mega_commit_does_not_block_normal_commits(tmp_db):
    """Normal commits after a mega-commit still produce co-change scores."""
    files_mega = "\n".join(f"src/file{i}.py" for i in range(60))
    log = (
        f"COMMIT|mega01|{_NOW - 2 * 86400}|Bot|initial import\n{files_mega}\n"
        f"\n"
        f"COMMIT|norm01|{_NOW - 86400}|Alice|fix auth\n"
        f"src/auth.py\nsrc/utils.py\n"
        f"\n"
        f"COMMIT|norm02|{_NOW - 43200}|Alice|fix auth again\n"
        f"src/auth.py\nsrc/utils.py\n"
    )
    # min_count=2 so we need both norm commits to show a pair
    miner = GitMiner(tmp_db.db_path.parent.parent, tmp_db, cochange_min_count=2)
    mock_result = MagicMock()
    mock_result.stdout = log
    with patch("subprocess.run", return_value=mock_result):
        miner.mine_commits()
    cnt = tmp_db.execute(
        "SELECT COUNT(*) FROM co_change_scores"
    ).fetchone()[0]
    assert cnt >= 1, "Normal commits after mega should still produce co-change scores"


def test_min_count_filters_single_commit_pairs(tmp_db):
    """A pair that co-occurs in only 1 commit must be dropped when min_count=3."""
    miner = GitMiner(Path("/fake/repo"), tmp_db, cochange_min_count=3)
    mock_result = MagicMock()
    mock_result.stdout = FAKE_GIT_LOG  # each pair appears in at most 2 commits
    with patch("subprocess.run", return_value=mock_result):
        miner.mine_commits()
    # auth.py + utils.py appear together only in abc123 (1 commit) → filtered
    cursor = tmp_db.execute(
        "SELECT COUNT(*) FROM co_change_scores"
    )
    assert cursor.fetchone()[0] == 0, (
        "With min_count=3 and pairs co-occurring in ≤2 commits, table must be empty"
    )
