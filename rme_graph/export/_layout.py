"""Shared 2D layout for visual exports (SVG, Obsidian Canvas).

Selects the most-connected nodes (so large graphs stay legible), computes a
spring layout with networkx, and returns normalized coordinates in [0, 1].
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import networkx as nx

from rme_graph.storage.db import Database

# Reused community palette (kept in sync with viz/generator.py).
PALETTE = [
    "#da7756", "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6",
    "#ef4444", "#06b6d4", "#84cc16", "#ec4899", "#14b8a6",
]


def build_layout(db: Database, max_nodes: int = 200, seed: int = 42
                 ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (nodes, edges) with normalized x/y in [0, 1].

    Nodes: {id, name, kind, community, x, y}. Edges: {source, target, kind}.
    The graph is capped to the top ``max_nodes`` by degree.
    """
    comm = {r["node_id"]: r["community_id"]
            for r in db.execute("SELECT node_id, community_id FROM node_communities").fetchall()}

    meta = {r["id"]: dict(r) for r in db.execute(
        "SELECT id, name, kind FROM nodes WHERE kind != 'concept'").fetchall()}

    G = nx.Graph()
    for nid in meta:
        G.add_node(nid)
    for r in db.execute(
        "SELECT source_id, target_id, kind FROM edges WHERE source_id != target_id"
    ).fetchall():
        if r["source_id"] in meta and r["target_id"] in meta:
            G.add_edge(r["source_id"], r["target_id"], kind=r["kind"])

    if G.number_of_nodes() == 0:
        return [], []

    # Keep the most-connected nodes for legibility.
    if G.number_of_nodes() > max_nodes:
        keep = {n for n, _ in sorted(G.degree, key=lambda x: x[1], reverse=True)[:max_nodes]}
        G = G.subgraph(keep).copy()

    pos = nx.spring_layout(G, seed=seed, k=None)
    xs = [p[0] for p in pos.values()] or [0.0]
    ys = [p[1] for p in pos.values()] or [0.0]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    spanx = (maxx - minx) or 1.0
    spany = (maxy - miny) or 1.0

    nodes_out: List[Dict[str, Any]] = []
    for nid, (x, y) in pos.items():
        m = meta.get(nid, {})
        nodes_out.append({
            "id": nid,
            "name": m.get("name", nid),
            "kind": m.get("kind", ""),
            "community": comm.get(nid, -1),
            "x": (x - minx) / spanx,
            "y": (y - miny) / spany,
        })

    edges_out = [{"source": u, "target": v, "kind": d.get("kind", "")}
                 for u, v, d in G.edges(data=True)]
    return nodes_out, edges_out


def community_color(community: int) -> str:
    if community is None or community < 0:
        return "#94a3b8"
    return PALETTE[community % len(PALETTE)]
