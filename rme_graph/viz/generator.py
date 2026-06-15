"""Visualization generator — produces an enhanced force-directed HTML graph.

Data passed to the template:
  nodes   — list of node objects with community, betweenness, pagerank, etc.
  edges   — list of {source, target, kind, why, call_context} dicts
  meta    — {communities: {id: color}, languages: [...], kinds: [...], stats: {...}}
"""

import sys
import json
import webbrowser
from pathlib import Path
from collections import defaultdict
from rme_graph.storage.db import Database

# 20-color palette for community assignment (cycles if > 20 communities)
_COMMUNITY_COLORS = [
    "#da7756", "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6",
    "#ef4444", "#06b6d4", "#84cc16", "#ec4899", "#14b8a6",
    "#f97316", "#6366f1", "#22c55e", "#eab308", "#a855f7",
    "#0ea5e9", "#d97706", "#7c3aed", "#059669", "#dc2626",
]


class Visualizer:
    def __init__(self, db: Database):
        self.db = db

    def build_graph_data(self) -> dict:
        """Build the flat graph payload for the force-directed template."""
        import json as _json

        # ── semantic cache ──
        sc_cur = self.db.execute(
            "SELECT node_id, purpose, domain, criticality FROM semantic_cache"
        )
        semantic = {r["node_id"]: dict(r) for r in sc_cur.fetchall()}

        # ── community assignments ──
        try:
            nc_cur = self.db.execute(
                "SELECT node_id, community_id FROM node_communities"
            )
            communities = {r["node_id"]: r["community_id"] for r in nc_cur.fetchall()}
        except Exception:
            communities = {}

        # ── node stats ──
        try:
            ns_cur = self.db.execute(
                "SELECT node_id, betweenness, pagerank, degree, is_god_node FROM node_stats"
            )
            stats = {r["node_id"]: dict(r) for r in ns_cur.fetchall()}
        except Exception:
            stats = {}

        # ── nodes ──
        node_cur = self.db.execute(
            "SELECT id, kind, name, file_path, language, line_start, raw_source FROM nodes"
        )
        nodes_out = []
        seen_communities = set()
        kinds_seen = set()
        langs_seen = set()

        for row in node_cur.fetchall():
            nid = row["id"]
            comm = communities.get(nid, -1)
            ns = stats.get(nid, {})
            sc = semantic.get(nid, {})

            seen_communities.add(comm)
            kinds_seen.add(row["kind"])
            if row["language"]:
                langs_seen.add(row["language"])

            nodes_out.append({
                "id": nid,
                "name": row["name"],
                "kind": row["kind"],
                "file_path": row["file_path"] or "",
                "language": row["language"] or "",
                "line_start": row["line_start"] or 0,
                "community": comm,
                "betweenness": round(ns.get("betweenness", 0.0) or 0.0, 6),
                "pagerank": round(ns.get("pagerank", 0.0) or 0.0, 6),
                "degree": ns.get("degree", 0) or 0,
                "is_god_node": bool(ns.get("is_god_node", 0)),
                "purpose": sc.get("purpose", ""),
                "domain": sc.get("domain", ""),
                "criticality": sc.get("criticality", ""),
                "raw_source": (row["raw_source"] or "")[:3000],
            })

        # ── edges ──
        edge_cur = self.db.execute(
            "SELECT source_id, target_id, kind, weight, confidence, metadata FROM edges"
        )
        edges_out = []
        node_ids = {n["id"] for n in nodes_out}
        for row in edge_cur.fetchall():
            if row["source_id"] not in node_ids or row["target_id"] not in node_ids:
                continue
            try:
                meta = _json.loads(row["metadata"] or "{}")
            except Exception:
                meta = {}
            edges_out.append({
                "source": row["source_id"],
                "target": row["target_id"],
                "kind": row["kind"],
                "weight": row["weight"] or 1.0,
                "confidence": row["confidence"] or "INFERRED",
                "why": meta.get("why", ""),
                "call_context": meta.get("call_context", ""),
                "coupling_strength": meta.get("coupling_strength", ""),
            })

        # ── community color map ──
        sorted_comms = sorted(c for c in seen_communities if c >= 0)
        comm_colors = {
            str(c): _COMMUNITY_COLORS[i % len(_COMMUNITY_COLORS)]
            for i, c in enumerate(sorted_comms)
        }
        comm_colors["-1"] = "#94a3b8"  # ungrouped nodes

        meta_out = {
            "communities": comm_colors,
            "kinds": sorted(kinds_seen),
            "languages": sorted(l for l in langs_seen if l and l != "concept"),
            "stats": {
                "total_nodes": len(nodes_out),
                "total_edges": len(edges_out),
                "total_communities": len(sorted_comms),
            },
        }

        return {"nodes": nodes_out, "edges": edges_out, "meta": meta_out}

    # Keep old method for any code that still calls build_hierarchy()
    def build_hierarchy(self) -> dict:
        data = self.build_graph_data()
        # Return a minimal tree-compatible structure so old callers don't crash
        return {"id": "root", "name": "Repository", "kind": "folder",
                "children": [], "_graph_data": data}

    def generate(self, output_path: Path, open_browser: bool = True):
        data = self.build_graph_data()
        payload = json.dumps(data)
        payload = payload.replace("<", "\\u003c").replace(">", "\\u003e")

        template_path = Path(__file__).parent / "template.html"
        html = template_path.read_text(encoding="utf-8")
        html = html.replace("GRAPH_PAYLOAD_PLACEHOLDER", payload)

        output_path.write_text(html, encoding="utf-8")
        print(f"Visualization written to {output_path}")

        # Only launch a browser when explicitly wanted AND attached to an
        # interactive terminal. In CI, hooks, or agent-run commands a surprise
        # browser launch is unwanted (and fails noisily on headless boxes) (#7).
        if open_browser and sys.stdout.isatty():
            webbrowser.open(f"file://{output_path.absolute()}")
