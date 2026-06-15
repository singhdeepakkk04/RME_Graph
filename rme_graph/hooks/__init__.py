"""Git hook installation for automatic incremental re-indexing.

`rme hook install` adds a marker-delimited block to the repo's post-commit and
post-checkout hooks that runs `rme index --incremental` in the background. A
mkdir-based lock (`.rme/index.lock`) prevents overlapping rebuilds — if one is
already running, the hook simply skips (the in-flight run reads the latest
working tree anyway).

All operations are idempotent: re-running install replaces the block in place;
uninstall strips only our block and preserves any other hook content.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Dict, List, Tuple

_BEGIN = "# >>> rme-hook >>>"
_END = "# <<< rme-hook <<<"

_HOOK_NAMES = ("post-commit", "post-checkout")

# POSIX-sh body. Git for Windows runs hooks via its bundled sh.exe, so this is
# portable. If `rme` is not on PATH the hook is a silent no-op.
_HOOK_BODY = """\
if command -v rme >/dev/null 2>&1; then
  if mkdir .rme/index.lock 2>/dev/null; then
    ( rme index --incremental >/dev/null 2>&1; rmdir .rme/index.lock ) &
  fi
fi
"""


def _resolve_git_dir(repo_root: Path) -> Path | None:
    """Return the .git directory, handling the worktree/submodule file form."""
    git_path = repo_root / ".git"
    if git_path.is_dir():
        return git_path
    if git_path.is_file():
        # Worktrees/submodules store: "gitdir: <path>"
        try:
            text = git_path.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if text.startswith("gitdir:"):
            target = text.split(":", 1)[1].strip()
            resolved = (repo_root / target).resolve() if not Path(target).is_absolute() else Path(target)
            return resolved
    return None


def _hooks_dir(repo_root: Path) -> Path | None:
    git_dir = _resolve_git_dir(repo_root)
    return (git_dir / "hooks") if git_dir else None


def _block() -> str:
    return f"{_BEGIN}\n{_HOOK_BODY}{_END}\n"


def _make_executable(path: Path) -> None:
    try:
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass  # Best effort; on Windows the bit is cosmetic.


def _upsert_hook(hooks_dir: Path, name: str) -> str:
    path = hooks_dir / name
    block = _block()

    if path.exists():
        content = path.read_text(encoding="utf-8")
        if _BEGIN in content and _END in content:
            start = content.index(_BEGIN)
            end = content.index(_END) + len(_END)
            new_content = content[:start] + block.rstrip("\n") + content[end:]
            action = "updated"
        else:
            sep = "" if content.endswith("\n") else "\n"
            new_content = content + sep + "\n" + block
            action = "extended"
    else:
        new_content = "#!/bin/sh\n" + block
        action = "created"

    path.write_text(new_content, encoding="utf-8")
    _make_executable(path)
    return f"{action} {path}"


def install(repo_root: Path) -> List[str]:
    """Install the rme block into post-commit and post-checkout hooks."""
    hooks_dir = _hooks_dir(repo_root)
    if hooks_dir is None:
        raise RuntimeError(
            "Not a git repository (no .git found). Run 'git init' first."
        )
    hooks_dir.mkdir(parents=True, exist_ok=True)
    return [_upsert_hook(hooks_dir, name) for name in _HOOK_NAMES]


def uninstall(repo_root: Path) -> List[str]:
    """Remove the rme block from the hooks, preserving any other content."""
    hooks_dir = _hooks_dir(repo_root)
    if hooks_dir is None:
        return ["not a git repository"]

    results: List[str] = []
    for name in _HOOK_NAMES:
        path = hooks_dir / name
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        if _BEGIN in content and _END in content:
            start = content.index(_BEGIN)
            end = content.index(_END) + len(_END)
            new_content = content[:start] + content[end:]
            # If only the shebang (or whitespace) remains, drop our standalone file.
            stripped = new_content.replace("#!/bin/sh", "").strip()
            if not stripped:
                path.unlink()
                results.append(f"removed {path}")
            else:
                path.write_text(new_content.rstrip() + "\n", encoding="utf-8")
                results.append(f"cleaned {path}")
    return results or ["nothing to uninstall"]


def status(repo_root: Path) -> Dict[str, bool]:
    """Return {hook_name: installed?} for each managed hook."""
    hooks_dir = _hooks_dir(repo_root)
    result: Dict[str, bool] = {}
    for name in _HOOK_NAMES:
        if hooks_dir is None:
            result[name] = False
            continue
        path = hooks_dir / name
        result[name] = path.exists() and _BEGIN in path.read_text(encoding="utf-8")
    return result
