"""Obsidian Canvas export — a .canvas JSON board grouped by community."""

from __future__ import annotations

import json
from pathlib import Path

from rme_graph.storage.db import Database
from rme_graph.export._layout import build_layout

# Obsidian Canvas accepts preset colors "1".."6".
_CANVAS_COLORS = ["1", "2", "3", "4", "5", "6"]
_SPAN_X, _SPAN_Y = 4000, 2600
_NODE_W, _NODE_H = 220, 60


def _canvas_color(community: int) -> str:
    if community is None or community < 0:
        return "0"
    return _CANVAS_COLORS[community % len(_CANVAS_COLORS)]


def export_canvas(db: Database, output_path: Path, max_nodes: int = 200) -> Path:
    """Write an Obsidian Canvas (.canvas) JSON file to *output_path*."""
    nodes, edges = build_layout(db, max_nodes=max_nodes)

    canvas_nodes = []
    for n in nodes:
        canvas_nodes.append({
            "id": n["id"],
            "type": "text",
            "x": int(n["x"] * _SPAN_X),
            "y": int(n["y"] * _SPAN_Y),
            "width": _NODE_W,
            "height": _NODE_H,
            "color": _canvas_color(n["community"]),
            "text": f"**{n['name']}**\n_{n['kind']}_",
        })

    canvas_edges = []
    for i, e in enumerate(edges):
        canvas_edges.append({
            "id": f"e{i}",
            "fromNode": e["source"],
            "toNode": e["target"],
            "label": e["kind"],
        })

    payload = {"nodes": canvas_nodes, "edges": canvas_edges}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
