"""Shared helpers for tree-sitter language extractors.

Keeps the newer extractors (Java/C/Ruby/C#) small and consistent. The cross-file
CALLS convention matches the existing Python/Go extractors: unresolved callee
names are stashed in node metadata under ``pending_calls`` and resolved after
all files are indexed by ExtractionCoordinator._resolve_pending_edges().
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

from tree_sitter import Node

from rme_graph.extraction.languages.base import ExtractedNode


def decode(node: Optional[Node]) -> str:
    return node.text.decode("utf-8", errors="replace") if node is not None else ""


def make_file_node(language: str, file_path: Path, source: bytes) -> Tuple[str, ExtractedNode]:
    """Build the canonical file node and return (file_id, node)."""
    rel_path = file_path.as_posix()
    file_id = f"{language}:{rel_path}:file"
    node = ExtractedNode(
        node_id=file_id, kind="file", name=file_path.name,
        file_path=rel_path, language=language,
        line_start=1, line_end=max(1, len(source.splitlines())),
        raw_source=source.decode("utf-8", errors="replace"),
    )
    return file_id, node


def collect_calls(
    body: Node,
    *,
    boundary: frozenset,
    call_type: str,
    get_callee: Callable[[Node], Optional[str]],
) -> List[str]:
    """Walk a body and return callee names, not recursing into nested definitions."""
    results: List[str] = []

    def walk(node: Node) -> None:
        if node.type in boundary:
            return
        if node.type == call_type:
            name = get_callee(node)
            if name:
                results.append(name)
        for child in node.children:
            walk(child)

    # Walk children of the body itself (the body node is not a boundary here).
    for child in body.children:
        walk(child)
    return results
