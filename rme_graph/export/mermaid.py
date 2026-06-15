"""Mermaid export — callflow diagram renderable in GitHub/GitLab/Notion."""

from __future__ import annotations
import re
from pathlib import Path
from typing import Optional
from rme_graph.storage.db import Database


def _safe_id(node_id: str) -> str:
    """Mermaid node IDs must be alphanumeric+underscore only."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", node_id)


def _label(name: str, kind: str) -> str:
    kind_icon = {
        "function": "fn",
        "class": "cls",
        "file": "file",
        "db_table": "db",
        "concept": "concept",
    }.get(kind, kind)
    # Escape Mermaid special chars
    name = name.replace('"', "'").replace("[", "(").replace("]", ")")
    return f'"{name} [{kind_icon}]"'


def export_mermaid(
    db: Database,
    output_path: Path,
    root_node_name: Optional[str] = None,
    depth: int = 3,
    edge_kinds: tuple = ("CALLS", "INHERITS", "IMPLEMENTS"),
) -> Path:
    """Write a Mermaid flowchart to *output_path*.

    If *root_node_name* is given, renders a focused callflow from that node
    up to *depth* hops. Otherwise renders the full CALLS/INHERITS graph
    (capped at 150 edges to stay readable).
    """
    import json

    # ---- build node lookup ----
    node_cur = db.execute(
        "SELECT id, name, kind FROM nodes WHERE kind != 'concept'"
    )
    nodes = {r["id"]: {"name": r["name"], "kind": r["kind"]} for r in node_cur.fetchall()}

    # ---- collect edges ----
    placeholders = ",".join("?" * len(edge_kinds))
    edge_cur = db.execute(
        f"SELECT source_id, target_id, kind, metadata FROM edges WHERE kind IN ({placeholders})",
        edge_kinds,
    )
    all_edges = [
        {
            "src": r["source_id"],
            "tgt": r["target_id"],
            "kind": r["kind"],
            "why": (json.loads(r["metadata"] or "{}") if r["metadata"] else {}).get("why", ""),
        }
        for r in edge_cur.fetchall()
        if r["source_id"] in nodes and r["target_id"] in nodes
    ]

    # ---- filter by root if specified ----
    if root_node_name:
        root_ids = {n_id for n_id, n in nodes.items() if n["name"] == root_node_name}
        if not root_ids:
            root_ids = {n_id for n_id, n in nodes.items()
                       if root_node_name.lower() in n["name"].lower()}

        included: set = set(root_ids)
        frontier = set(root_ids)
        for _ in range(depth):
            next_frontier = set()
            for e in all_edges:
                if e["src"] in frontier:
                    next_frontier.add(e["tgt"])
                    included.add(e["tgt"])
            frontier = next_frontier

        all_edges = [e for e in all_edges if e["src"] in included and e["tgt"] in included]
    else:
        # Cap at 150 edges for full-graph mode
        all_edges = all_edges[:150]

    # ---- render ----
    lines = ["flowchart TD"]

    # Node definitions with style classes
    mentioned: set = set()
    for e in all_edges:
        for nid in (e["src"], e["tgt"]):
            if nid not in mentioned:
                n = nodes[nid]
                safe = _safe_id(nid)
                lines.append(f"    {safe}[{_label(n['name'], n['kind'])}]")
                mentioned.add(nid)

    lines.append("")

    # Edge definitions
    for e in all_edges:
        src_safe = _safe_id(e["src"])
        tgt_safe = _safe_id(e["tgt"])
        if e["kind"] == "CALLS":
            if e["why"]:
                why_short = e["why"][:40].rstrip() + ("…" if len(e["why"]) > 40 else "")
                lines.append(f'    {src_safe} -->|"{why_short}"| {tgt_safe}')
            else:
                lines.append(f"    {src_safe} --> {tgt_safe}")
        elif e["kind"] in ("INHERITS", "IMPLEMENTS"):
            lines.append(f"    {src_safe} -.->|{e['kind']}| {tgt_safe}")
        else:
            lines.append(f"    {src_safe} --> {tgt_safe}")

    # Style classes
    lines += [
        "",
        "    classDef fn fill:#fde8d8,stroke:#da7756,color:#1e293b",
        "    classDef cls fill:#dbeafe,stroke:#3b82f6,color:#1e293b",
        "    classDef file fill:#f1f5f9,stroke:#94a3b8,color:#1e293b",
        "    classDef db fill:#fef3c7,stroke:#f59e0b,color:#1e293b",
    ]

    # Apply classes
    fn_nodes = [_safe_id(nid) for nid in mentioned if nodes[nid]["kind"] == "function"]
    cls_nodes = [_safe_id(nid) for nid in mentioned if nodes[nid]["kind"] == "class"]
    file_nodes = [_safe_id(nid) for nid in mentioned if nodes[nid]["kind"] == "file"]
    db_nodes = [_safe_id(nid) for nid in mentioned if nodes[nid]["kind"] == "db_table"]

    if fn_nodes:   lines.append(f"    class {','.join(fn_nodes)} fn")
    if cls_nodes:  lines.append(f"    class {','.join(cls_nodes)} cls")
    if file_nodes: lines.append(f"    class {','.join(file_nodes)} file")
    if db_nodes:   lines.append(f"    class {','.join(db_nodes)} db")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
