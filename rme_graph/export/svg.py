"""SVG export — a static, self-contained vector graph for docs and PRs."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from rme_graph.storage.db import Database
from rme_graph.export._layout import build_layout, community_color

_W, _H, _MARGIN = 1600, 1000, 60


def export_svg(db: Database, output_path: Path, max_nodes: int = 200) -> Path:
    """Write a static SVG rendering of the graph to *output_path*."""
    nodes, edges = build_layout(db, max_nodes=max_nodes)

    def sx(x: float) -> float:
        return _MARGIN + x * (_W - 2 * _MARGIN)

    def sy(y: float) -> float:
        return _MARGIN + y * (_H - 2 * _MARGIN)

    pos = {n["id"]: n for n in nodes}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_W}" height="{_H}" '
        f'viewBox="0 0 {_W} {_H}" font-family="sans-serif">',
        f'<rect width="{_W}" height="{_H}" fill="#0f172a"/>',
    ]

    # Edges first (under nodes).
    for e in edges:
        s, t = pos.get(e["source"]), pos.get(e["target"])
        if not s or not t:
            continue
        parts.append(
            f'<line x1="{sx(s["x"]):.1f}" y1="{sy(s["y"]):.1f}" '
            f'x2="{sx(t["x"]):.1f}" y2="{sy(t["y"]):.1f}" '
            f'stroke="#334155" stroke-width="1" opacity="0.6"/>'
        )

    # Nodes + labels.
    for n in nodes:
        cx, cy = sx(n["x"]), sy(n["y"])
        color = community_color(n["community"])
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{color}"/>')
        parts.append(
            f'<text x="{cx + 8:.1f}" y="{cy + 4:.1f}" font-size="11" '
            f'fill="#e2e8f0">{escape(n["name"][:40])}</text>'
        )

    if not nodes:
        parts.append(
            f'<text x="{_W//2}" y="{_H//2}" font-size="24" fill="#e2e8f0" '
            f'text-anchor="middle">Empty graph — run rme index</text>'
        )

    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path
