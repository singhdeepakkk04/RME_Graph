"""Tests for `rme install` / `rme uninstall` instruction writers."""
import json
import pytest

from rme_graph import install as installer


def test_agents_creates_block(tmp_path):
    installer.install("agents", tmp_path)
    agents = tmp_path / "AGENTS.md"
    assert agents.exists()
    text = agents.read_text(encoding="utf-8")
    assert installer._BEGIN in text and installer._END in text
    assert "rme query" in text


def test_install_is_idempotent(tmp_path):
    installer.install("agents", tmp_path)
    installer.install("agents", tmp_path)
    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    # Exactly one block after two installs.
    assert text.count(installer._BEGIN) == 1
    assert text.count(installer._END) == 1


def test_install_preserves_existing_content(tmp_path):
    agents = tmp_path / "AGENTS.md"
    agents.write_text("# My project\n\nKeep this line.\n", encoding="utf-8")
    installer.install("agents", tmp_path)
    text = agents.read_text(encoding="utf-8")
    assert "Keep this line." in text
    assert installer._BEGIN in text


def test_claude_writes_settings_hook(tmp_path):
    installer.install("claude", tmp_path)
    settings = tmp_path / ".claude" / "settings.json"
    assert settings.exists()
    data = json.loads(settings.read_text(encoding="utf-8"))
    hooks = data["hooks"]["PreToolUse"]
    commands = [h["command"] for entry in hooks for h in entry["hooks"]]
    assert any(installer._HOOK_SENTINEL in c for c in commands)
    assert (tmp_path / "CLAUDE.md").exists()
    assert (tmp_path / ".claude" / "skills" / "rme" / "SKILL.md").exists()


def test_claude_settings_merge_preserves_keys(tmp_path):
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"model": "opus", "hooks": {"PreToolUse": []}}),
                        encoding="utf-8")
    installer.install("claude", tmp_path)
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data["model"] == "opus"  # untouched
    assert len(data["hooks"]["PreToolUse"]) == 1


def test_claude_settings_hook_not_duplicated(tmp_path):
    installer.install("claude", tmp_path)
    installer.install("claude", tmp_path)
    data = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert len(data["hooks"]["PreToolUse"]) == 1


def test_cursor_has_frontmatter(tmp_path):
    installer.install("cursor", tmp_path)
    mdc = tmp_path / ".cursor" / "rules" / "rme.mdc"
    text = mdc.read_text(encoding="utf-8")
    assert text.startswith("---")
    assert "alwaysApply: true" in text
    assert installer._BEGIN in text


def test_install_all_writes_every_target(tmp_path):
    installer.install("all", tmp_path)
    assert (tmp_path / "AGENTS.md").exists()
    assert (tmp_path / "CLAUDE.md").exists()
    assert (tmp_path / "GEMINI.md").exists()
    assert (tmp_path / ".cursor" / "rules" / "rme.mdc").exists()
    assert (tmp_path / ".windsurf" / "rules" / "rme.md").exists()


def test_unknown_platform_raises(tmp_path):
    with pytest.raises(ValueError):
        installer.install("notreal", tmp_path)


def test_uninstall_removes_block_and_hook(tmp_path):
    installer.install("claude", tmp_path)
    installer.uninstall(tmp_path)
    claude = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert installer._BEGIN not in claude
    data = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    commands = [h["command"] for entry in data["hooks"]["PreToolUse"]
                for h in entry["hooks"]]
    assert not any(installer._HOOK_SENTINEL in c for c in commands)


def test_uninstall_keeps_user_content(tmp_path):
    agents = tmp_path / "AGENTS.md"
    agents.write_text("# Mine\n\nimportant\n", encoding="utf-8")
    installer.install("agents", tmp_path)
    installer.uninstall(tmp_path)
    text = agents.read_text(encoding="utf-8")
    assert "important" in text
    assert installer._BEGIN not in text
