"""Install RME usage instructions into AI coding agents.

Writes always-on guidance so agents prefer the RME knowledge graph over raw
grep/glob, and registers an MCP server entry where the platform supports it.

Every writer is **idempotent**: instruction blocks are delimited by stable
marker comments and re-running replaces the block in place rather than
appending duplicates. JSON settings are merged, never clobbered.

Supported platforms:
  claude    — CLAUDE.md + .claude/settings.json PreToolUse hook + skill stub
  cursor    — .cursor/rules/rme.mdc (alwaysApply)
  windsurf  — .windsurf/rules/rme.md
  gemini    — GEMINI.md
  codex     — AGENTS.md (+ .codex note)
  agents    — AGENTS.md only (generic; read by Codex, Aider, OpenCode, ...)
  all       — every project-scoped target above
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

_BEGIN = "<!-- BEGIN RME -->"
_END = "<!-- END RME -->"

# Sentinels embedded in hook commands so we can detect our own hooks on re-run.
_HOOK_SENTINEL = "rme-pretooluse-reminder"
_UPDATE_HOOK_SENTINEL = "rme-posttooluse-update"

# Shared, ASCII-only instruction text (Windows cp1252 consoles choke on fancy
# punctuation, so keep this portable).
INSTRUCTION_BODY = """\
## Repository Memory Engine (RME)

This repository has RME installed: a queryable SQLite knowledge graph of the
codebase (.rme/memory.db). Prefer it over raw `grep`/`find`/`glob` - it
answers in pointers, not file dumps, and saves most of your context budget.

ANSWERING QUESTIONS about the codebase (do this BEFORE grep or reading files):
- `rme query "<question>"` - natural language is fine. Returns ranked
  file:line pointers with a one-line purpose. Read ONLY those line ranges.
- `rme query "<question>" --expand` - also shows the 1-hop wiring of the top
  hits (who calls what). Often answers architecture questions with zero
  file reads.
- `rme stats` / `rme god-nodes` - orient: languages, communities, and the
  load-bearing symbols of this repo.

BEFORE EDITING a file (this is where RME saves you from breaking things):
- `rme impact <file>` - blast radius: every node affected by changing it.
- `rme tests <file>` - the test files that cover it. Run these after editing.
- `rme cochange <file>` - files that historically change together with it;
  if you edit one, check whether the partners need the same change.

EXPLORING structure:
- `rme neighbors <name>` - direct callers/callees/imports of a symbol.
- `rme path <a> <b>` - the relationship chain between two symbols.
- `rme community <id>` - members of a tightly-coupled cluster.

AFTER YOUR EDITS:
- `rme update` - fast AST-only re-index of changed files (no API cost,
  takes seconds). Keeps the graph truthful for your next query.

If `.rme/memory.db` is missing, run `rme init && rme index` first.
The MCP server (`rme serve`) exposes the same tools programmatically,
including pack_context (budgeted one-shot context assembly).
Only fall back to grep/glob when an RME query returns nothing relevant.
"""


def _block() -> str:
    return f"{_BEGIN}\n{INSTRUCTION_BODY}{_END}\n"


def _upsert_block(path: Path, *, header: str | None = None) -> str:
    """Insert or replace the RME marker block in a markdown file.

    Returns a short status string for reporting. Creates parent dirs and the
    file if needed. Preserves all content outside the markers.
    """
    block = _block()
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        content = path.read_text(encoding="utf-8")
        if _BEGIN in content and _END in content:
            start = content.index(_BEGIN)
            end = content.index(_END) + len(_END)
            # Keep a trailing newline after the replaced block.
            new_content = content[:start] + _block().rstrip("\n") + content[end:]
            action = "updated"
        else:
            sep = "" if content.endswith("\n") else "\n"
            new_content = content + sep + "\n" + block
            action = "appended to"
    else:
        prefix = f"{header}\n\n" if header else ""
        new_content = prefix + block
        action = "created"

    path.write_text(new_content, encoding="utf-8")
    return f"{action} {path}"


def _merge_claude_settings(settings_path: Path) -> str:
    """Add RME hooks to .claude/settings.json (idempotent, merge-only).

    Two hooks:
      * PreToolUse on Bash|Grep|Glob - a one-line reminder to prefer the graph.
      * PostToolUse on Edit|Write|MultiEdit|NotebookEdit - runs
        `rme update` so the graph stays current DURING the agent session.
        This is free (AST-only) and is the freshness loop that makes agents
        trust the graph: a stale graph gets abandoned after one wrong answer.
    """
    settings_path.parent.mkdir(parents=True, exist_ok=True)

    data = {}
    if settings_path.exists():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            return f"skipped {settings_path} (existing file is not valid JSON)"
    if not isinstance(data, dict):
        return f"skipped {settings_path} (unexpected JSON shape)"

    hooks = data.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        return f"skipped {settings_path} (hooks key is not an object)"

    changed = []

    pretool = hooks.setdefault("PreToolUse", [])
    if isinstance(pretool, list):
        present = any(
            _HOOK_SENTINEL in str(h.get("command", ""))
            for entry in pretool
            for h in (entry or {}).get("hooks", [])
        )
        if not present:
            command = (
                "python -c \""
                "print('RME [%s]: prefer rme query/impact/neighbors over raw grep/glob')"
                "\"" % _HOOK_SENTINEL
            )
            pretool.append({
                "matcher": "Bash|Grep|Glob",
                "hooks": [{"type": "command", "command": command}],
            })
            changed.append("PreToolUse reminder")

    posttool = hooks.setdefault("PostToolUse", [])
    if isinstance(posttool, list):
        present = any(
            _UPDATE_HOOK_SENTINEL in str(h.get("command", ""))
            for entry in posttool
            for h in (entry or {}).get("hooks", [])
        )
        if not present:
            # `rme update` skips unchanged files by content hash, so this is
            # cheap even on large repos. Output suppressed; failures must
            # never block the agent's edit, hence the trailing exit 0 shape.
            update_cmd = f"rme update --quiet # {_UPDATE_HOOK_SENTINEL}"
            posttool.append({
                "matcher": "Edit|Write|MultiEdit|NotebookEdit",
                "hooks": [{"type": "command", "command": update_cmd, "timeout": 120}],
            })
            changed.append("PostToolUse auto-update")

    if not changed:
        return f"unchanged {settings_path} (hooks already present)"
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return f"updated {settings_path} (added {', '.join(changed)})"


def _merge_mcp_json(root: Path) -> str:
    """Register the RME MCP server in the project's .mcp.json (Claude Code).

    Merge-only: other servers are preserved; an existing `rme` entry is left
    untouched so user customizations survive re-runs.
    """
    mcp_path = root / ".mcp.json"
    data = {}
    if mcp_path.exists():
        try:
            data = json.loads(mcp_path.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            return f"skipped {mcp_path} (existing file is not valid JSON)"
    if not isinstance(data, dict):
        return f"skipped {mcp_path} (unexpected JSON shape)"

    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        return f"skipped {mcp_path} (mcpServers is not an object)"
    if "rme" in servers:
        return f"unchanged {mcp_path} (rme server already registered)"

    servers["rme"] = {"command": "rme", "args": ["serve"]}
    mcp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return f"updated {mcp_path} (registered rme MCP server)"


# ---------------------------------------------------------------------------
# Per-platform writers
# ---------------------------------------------------------------------------

def install_agents(root: Path) -> List[str]:
    return [_upsert_block(root / "AGENTS.md", header="# Agent Instructions")]


def install_claude(root: Path, global_scope: bool = False) -> List[str]:
    results: List[str] = []
    if global_scope:
        home = Path.home()
        results.append(_upsert_block(home / ".claude" / "CLAUDE.md",
                                     header="# Global Agent Instructions"))
        results.append(_merge_claude_settings(home / ".claude" / "settings.json"))
    else:
        results.append(_upsert_block(root / "CLAUDE.md", header="# Agent Instructions"))
        results.append(_merge_claude_settings(root / ".claude" / "settings.json"))
        results.append(_merge_mcp_json(root))
        # Lightweight skill stub for progressive disclosure.
        skill = root / ".claude" / "skills" / "rme" / "SKILL.md"
        results.append(_upsert_block(skill, header="# RME Skill"))
    return results


def install_cursor(root: Path) -> List[str]:
    path = root / ".cursor" / "rules" / "rme.mdc"
    path.parent.mkdir(parents=True, exist_ok=True)
    frontmatter = "---\ndescription: Use RME knowledge graph instead of grep\nalwaysApply: true\n---\n\n"
    # Cursor .mdc files use YAML frontmatter; keep the marker block beneath it.
    if path.exists() and _BEGIN in path.read_text(encoding="utf-8"):
        return [_upsert_block(path)]
    path.write_text(frontmatter + _block(), encoding="utf-8")
    return [f"created {path}"]


def install_windsurf(root: Path) -> List[str]:
    return [_upsert_block(root / ".windsurf" / "rules" / "rme.md", header="# RME Rules")]


def install_gemini(root: Path) -> List[str]:
    return [_upsert_block(root / "GEMINI.md", header="# Agent Instructions")]


def install_codex(root: Path) -> List[str]:
    return install_agents(root)


_PLATFORMS = {
    "claude": install_claude,
    "cursor": install_cursor,
    "windsurf": install_windsurf,
    "gemini": install_gemini,
    "codex": install_codex,
    "agents": install_agents,
}


def install(platform: str, root: Path, global_scope: bool = False) -> List[str]:
    """Install instructions for one platform or 'all'. Returns status lines."""
    platform = (platform or "claude").lower()

    if platform == "all":
        results: List[str] = []
        for name, fn in _PLATFORMS.items():
            if name == "claude":
                results += fn(root, global_scope=global_scope)
            else:
                results += fn(root)
        return results

    if platform not in _PLATFORMS:
        raise ValueError(
            f"Unknown platform: {platform!r}. "
            f"Choose from: {', '.join(sorted(_PLATFORMS))}, all."
        )

    fn = _PLATFORMS[platform]
    if platform == "claude":
        return fn(root, global_scope=global_scope)
    return fn(root)


# ---------------------------------------------------------------------------
# Uninstall
# ---------------------------------------------------------------------------

_UNINSTALL_TARGETS = [
    "AGENTS.md", "CLAUDE.md", "GEMINI.md",
    ".cursor/rules/rme.mdc",
    ".windsurf/rules/rme.md",
    ".claude/skills/rme/SKILL.md",
]


def uninstall(root: Path) -> List[str]:
    """Remove RME instruction blocks from all known project-scoped targets.

    Strips only the marker block; files that become empty are left in place
    (we never delete user files). Settings.json hooks are removed by sentinel.
    """
    results: List[str] = []
    for rel in _UNINSTALL_TARGETS:
        path = root / rel
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        if _BEGIN in content and _END in content:
            start = content.index(_BEGIN)
            end = content.index(_END) + len(_END)
            new_content = (content[:start] + content[end:]).rstrip() + "\n"
            path.write_text(new_content, encoding="utf-8")
            results.append(f"cleaned {path}")

    # Remove our hooks from settings.json by sentinel.
    settings_path = root / ".claude" / "settings.json"
    if settings_path.exists():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8") or "{}")
            removed = False
            for event, sentinel in (("PreToolUse", _HOOK_SENTINEL),
                                    ("PostToolUse", _UPDATE_HOOK_SENTINEL)):
                entries = data.get("hooks", {}).get(event, [])
                kept = [
                    entry for entry in entries
                    if not any(sentinel in str(h.get("command", ""))
                               for h in (entry or {}).get("hooks", []))
                ]
                if len(kept) != len(entries):
                    data["hooks"][event] = kept
                    removed = True
            if removed:
                settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                results.append(f"removed hooks from {settings_path}")
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass

    # Remove the rme MCP server registration (leave other servers intact).
    mcp_path = root / ".mcp.json"
    if mcp_path.exists():
        try:
            data = json.loads(mcp_path.read_text(encoding="utf-8") or "{}")
            servers = data.get("mcpServers", {})
            if isinstance(servers, dict) and "rme" in servers:
                del servers["rme"]
                mcp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                results.append(f"removed rme server from {mcp_path}")
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass

    return results or ["nothing to uninstall"]
