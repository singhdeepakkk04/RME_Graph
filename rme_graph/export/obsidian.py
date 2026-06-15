"""Obsidian vault export — one markdown note per node, edges become [[wikilinks]]."""

from __future__ import annotations
import re
from pathlib import Path
from typing import Dict
from rme_graph.storage.db import Database


def _safe_filename(name: str) -> str:
    """Strip Obsidian-illegal characters from a note filename."""
    name = re.sub(r'[\\/:*?"<>|#^[\]]', "_", name)
    return name.strip(". ")[:100] or "unnamed"


def export_obsidian(db: Database, vault_path: Path) -> Path:
    """Export the RME graph as an Obsidian vault to *vault_path*.

    Structure:
      vault/
        _index.md           — summary note with stats and community list
        concepts/           — one note per semantic domain concept
        <language>/         — one subfolder per language
          <filename>/       — one subfolder per source file
            <node>.md       — one note per function/class

    Each note contains:
      - YAML frontmatter (kind, language, community, betweenness, is_god_node)
      - Purpose from semantic_cache (if available)
      - Incoming and outgoing [[wikilinks]] grouped by edge kind
      - Source code fenced block (if available)
    """
    vault_path.mkdir(parents=True, exist_ok=True)

    import json

    # ---- fetch all nodes ----
    node_cur = db.execute("""
        SELECT n.id, n.kind, n.name, n.file_path, n.language,
               n.raw_source,
               COALESCE(nc.community_id, -1) AS community,
               COALESCE(ns.betweenness, 0.0) AS betweenness,
               COALESCE(ns.is_god_node, 0) AS is_god_node,
               COALESCE(sc.purpose, '') AS purpose,
               COALESCE(sc.domain, '') AS domain,
               COALESCE(sc.criticality, '') AS criticality,
               COALESCE(sc.side_effects, '') AS side_effects
        FROM nodes n
        LEFT JOIN node_communities nc ON nc.node_id = n.id
        LEFT JOIN node_stats ns ON ns.node_id = n.id
        LEFT JOIN semantic_cache sc ON sc.node_id = n.id
    """)
    nodes: Dict[str, dict] = {}
    for row in node_cur.fetchall():
        nodes[row["id"]] = dict(row)

    # ---- fetch all edges ----
    edge_cur = db.execute("SELECT source_id, target_id, kind, metadata FROM edges")
    outgoing: Dict[str, list] = {}
    incoming: Dict[str, list] = {}
    for row in edge_cur.fetchall():
        try:
            meta = json.loads(row["metadata"] or "{}")
        except Exception:
            meta = {}
        entry = {"id": row["target_id"], "kind": row["kind"],
                 "why": meta.get("why", ""), "call_context": meta.get("call_context", "")}
        outgoing.setdefault(row["source_id"], []).append(entry)
        incoming.setdefault(row["target_id"], []).append(
            {"id": row["source_id"], "kind": row["kind"], "why": meta.get("why", "")}
        )

    # ---- id → note path mapping (built before writing) ----
    note_paths: Dict[str, str] = {}  # node_id → relative obsidian path (for wikilinks)

    def get_note_dir(node: dict) -> Path:
        kind = node["kind"]
        lang = node["language"] or "unknown"
        if kind == "concept":
            return vault_path / "concepts"
        if kind == "file":
            return vault_path / lang
        file_path = node["file_path"] or ""
        file_stem = Path(file_path).stem if file_path else "unknown"
        return vault_path / lang / file_stem

    for node_id, node in nodes.items():
        note_dir = get_note_dir(node)
        filename = _safe_filename(node["name"]) + ".md"
        note_paths[node_id] = filename  # just filename for wikilinks

    # ---- write notes ----
    written = 0
    for node_id, node in nodes.items():
        note_dir = get_note_dir(node)
        note_dir.mkdir(parents=True, exist_ok=True)
        filename = _safe_filename(node["name"]) + ".md"
        note_file = note_dir / filename

        god_flag = "⚡ God Node — " if node["is_god_node"] else ""
        lines = [
            "---",
            f"rme_id: \"{node_id}\"",
            f"kind: {node['kind']}",
            f"language: {node['language'] or 'unknown'}",
            f"community: {node['community']}",
            f"betweenness: {node['betweenness']:.4f}",
            f"is_god_node: {'true' if node['is_god_node'] else 'false'}",
        ]
        if node["criticality"]:
            lines.append(f"criticality: {node['criticality']}")
        if node["domain"]:
            lines.append(f"domain: {node['domain']}")
        lines += ["---", ""]

        # Title
        lines.append(f"# {god_flag}{node['name']}")
        lines.append("")

        # Purpose
        if node["purpose"]:
            lines.append(f"> {node['purpose']}")
            lines.append("")

        if node["side_effects"]:
            lines.append(f"**Side effects:** {node['side_effects']}")
            lines.append("")

        if node["file_path"]:
            lines.append(f"**File:** `{node['file_path']}`")
            lines.append("")

        # Outgoing edges grouped by kind
        out_edges = outgoing.get(node_id, [])
        if out_edges:
            from itertools import groupby
            out_edges_sorted = sorted(out_edges, key=lambda x: x["kind"])
            lines.append("## Dependencies")
            lines.append("")
            for kind, group in groupby(out_edges_sorted, key=lambda x: x["kind"]):
                lines.append(f"### {kind}")
                for e in group:
                    tgt = nodes.get(e["id"])
                    tgt_name = tgt["name"] if tgt else e["id"].split(":")[-1]
                    link = f"[[{_safe_filename(tgt_name)}]]"
                    why_str = f" — *{e['why']}*" if e["why"] else ""
                    ctx_str = f" `{e['call_context']}`" if e.get("call_context") else ""
                    lines.append(f"- {link}{ctx_str}{why_str}")
                lines.append("")

        # Incoming edges
        in_edges = incoming.get(node_id, [])
        if in_edges:
            lines.append("## Called By")
            lines.append("")
            for e in in_edges:
                src = nodes.get(e["id"])
                src_name = src["name"] if src else e["id"].split(":")[-1]
                link = f"[[{_safe_filename(src_name)}]]"
                why_str = f" — *{e['why']}*" if e["why"] else ""
                lines.append(f"- {link} [{e['kind']}]{why_str}")
            lines.append("")

        # Source code
        raw = node.get("raw_source") or ""
        if raw.strip():
            lang = node["language"] or ""
            lines.append("## Source")
            lines.append("")
            lines.append(f"```{lang}")
            lines.append(raw[:4000])  # cap at 4000 chars
            if len(raw) > 4000:
                lines.append("# … (truncated)")
            lines.append("```")
            lines.append("")

        note_file.write_text("\n".join(lines), encoding="utf-8")
        written += 1

    # ---- _index.md ----
    total_nodes = len(nodes)
    total_edges = sum(len(v) for v in outgoing.values())

    # Community summary
    community_counts: Dict[int, int] = {}
    for node in nodes.values():
        c = node["community"]
        community_counts[c] = community_counts.get(c, 0) + 1

    god_nodes = [n for n in nodes.values() if n["is_god_node"]]

    index_lines = [
        "# RME Repository Index",
        "",
        f"**{total_nodes}** nodes · **{total_edges}** edges · **{len(community_counts)}** communities",
        "",
        "## Communities",
        "",
    ]
    for comm_id, count in sorted(community_counts.items(), key=lambda x: -x[1]):
        if comm_id == -1:
            continue
        index_lines.append(f"- Community {comm_id}: {count} nodes")
    index_lines.append("")

    if god_nodes:
        index_lines.append("## God Nodes (Highest Impact)")
        index_lines.append("")
        for n in sorted(god_nodes, key=lambda x: -x["betweenness"])[:10]:
            index_lines.append(f"- [[{_safe_filename(n['name'])}]] — betweenness {n['betweenness']:.4f}")
        index_lines.append("")

    (vault_path / "_index.md").write_text("\n".join(index_lines), encoding="utf-8")

    return vault_path
