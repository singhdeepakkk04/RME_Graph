"""Tests for git hook installation."""
import pytest

from rme_graph import hooks


def _make_git_repo(tmp_path):
    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    return tmp_path


def test_install_creates_hooks(tmp_path):
    _make_git_repo(tmp_path)
    results = hooks.install(tmp_path)
    assert len(results) == 2
    for name in ("post-commit", "post-checkout"):
        path = tmp_path / ".git" / "hooks" / name
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert hooks._BEGIN in content and hooks._END in content
        assert "rme index --incremental" in content
        assert content.startswith("#!/bin/sh")


def test_install_idempotent(tmp_path):
    _make_git_repo(tmp_path)
    hooks.install(tmp_path)
    hooks.install(tmp_path)
    content = (tmp_path / ".git" / "hooks" / "post-commit").read_text(encoding="utf-8")
    assert content.count(hooks._BEGIN) == 1


def test_install_preserves_existing_hook(tmp_path):
    _make_git_repo(tmp_path)
    pc = tmp_path / ".git" / "hooks" / "post-commit"
    pc.write_text("#!/bin/sh\necho existing-hook\n", encoding="utf-8")
    hooks.install(tmp_path)
    content = pc.read_text(encoding="utf-8")
    assert "echo existing-hook" in content
    assert hooks._BEGIN in content


def test_status_reports_state(tmp_path):
    _make_git_repo(tmp_path)
    before = hooks.status(tmp_path)
    assert before == {"post-commit": False, "post-checkout": False}
    hooks.install(tmp_path)
    after = hooks.status(tmp_path)
    assert after == {"post-commit": True, "post-checkout": True}


def test_uninstall_removes_block(tmp_path):
    _make_git_repo(tmp_path)
    pc = tmp_path / ".git" / "hooks" / "post-commit"
    pc.write_text("#!/bin/sh\necho existing-hook\n", encoding="utf-8")
    hooks.install(tmp_path)
    hooks.uninstall(tmp_path)
    content = pc.read_text(encoding="utf-8")
    assert hooks._BEGIN not in content
    assert "echo existing-hook" in content  # user content preserved


def test_uninstall_deletes_standalone_hook(tmp_path):
    _make_git_repo(tmp_path)
    hooks.install(tmp_path)
    # post-checkout was created solely by us -> removed entirely on uninstall.
    hooks.uninstall(tmp_path)
    assert not (tmp_path / ".git" / "hooks" / "post-checkout").exists()


def test_install_non_git_raises(tmp_path):
    with pytest.raises(RuntimeError):
        hooks.install(tmp_path)


def test_worktree_git_file_form(tmp_path):
    # .git as a file pointing to a real gitdir (worktree/submodule layout).
    real_git = tmp_path / "realgit"
    (real_git / "hooks").mkdir(parents=True)
    (tmp_path / ".git").write_text(f"gitdir: {real_git}\n", encoding="utf-8")
    results = hooks.install(tmp_path)
    assert len(results) == 2
    assert (real_git / "hooks" / "post-commit").exists()
