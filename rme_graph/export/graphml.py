"""GraphML export — standard XML format readable by Gephi, yEd, Cytoscape."""

from __future__ import annotations
import xml.etree.ElementTree as ET
from pathlib import Path
from rme_graph.storage.db import Database


def export_graphml(db: Database, output_path: Path) -> Path:
    """Write the full graph to *output_path* in GraphML format.

    Node attributes exported: kind, name, file_path, language, community,
    betweenness, pagerank, is_god_node, purpose.
    Edge attributes exported: kind, weight, confidence, why, call_context.
    """
    # ---- root + key declarations ----
    root = ET.Element("graphml", {
        "xmlns": "http://graphml.graphdrawing.org/graphml",
        "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        "xsi:schemaLocation": (
            "http://graphml.graphdrawing.org/graphml "
            "http://graphml.graphdrawing.org/graphml/1.0/graphml.xsd"
        ),
    })

    def key(id_, for_, name, type_):
        ET.SubElement(root, "key", {"id": id_, "for": for_,
                                    "attr.name": name, "attr.type": type_})

    # Node keys
    key("d_kind",        "node", "kind",        "string")
    key("d_name",        "node", "name",         "string")
    key("d_file",        "node", "file_path",    "string")
    key("d_lang",        "node", "language",     "string")
    key("d_community",   "node", "community",    "int")
    key("d_between",     "node", "betweenness",  "double")
    key("d_pagerank",    "node", "pagerank",      "double")
    key("d_god",         "node", "is_god_node",  "boolean")
    key("d_purpose",     "node", "purpose",      "string")
    # Edge keys
    key("e_kind",        "edge", "kind",          "string")
    key("e_weight",      "edge", "weight",        "double")
    key("e_confidence",  "edge", "confidence",    "string")
    key("e_why",         "edge", "why",           "string")
    key("e_ctx",         "edge", "call_context",  "string")

    graph_el = ET.SubElement(root, "graph", {
        "id": "G", "edgedefault": "directed"
    })

    # ---- fetch data ----
    nodes_cur = db.execute("""
        SELECT n.id, n.kind, n.name, n.file_path, n.language,
               COALESCE(nc.community_id, -1) AS community,
               COALESCE(ns.betweenness, 0.0) AS betweenness,
               COALESCE(ns.pagerank, 0.0) AS pagerank,
               COALESCE(ns.is_god_node, 0) AS is_god_node,
               COALESCE(sc.purpose, '') AS purpose
        FROM nodes n
        LEFT JOIN node_communities nc ON nc.node_id = n.id
        LEFT JOIN node_stats ns ON ns.node_id = n.id
        LEFT JOIN semantic_cache sc ON sc.node_id = n.id
        WHERE n.kind != 'concept'
    """)

    import json
    for row in nodes_cur.fetchall():
        node_el = ET.SubElement(graph_el, "node", {"id": row["id"]})
        def nd(key_id, val):
            d = ET.SubElement(node_el, "data", {"key": key_id})
            d.text = str(val)
        nd("d_kind",      row["kind"])
        nd("d_name",      row["name"])
        nd("d_file",      row["file_path"] or "")
        nd("d_lang",      row["language"] or "")
        nd("d_community", row["community"])
        nd("d_between",   row["betweenness"])
        nd("d_pagerank",  row["pagerank"])
        nd("d_god",       "true" if row["is_god_node"] else "false")
        nd("d_purpose",   row["purpose"])

    edges_cur = db.execute("""
        SELECT source_id, target_id, kind, weight, confidence, metadata
        FROM edges
    """)
    edge_idx = 0
    for row in edges_cur.fetchall():
        try:
            meta = json.loads(row["metadata"] or "{}")
        except Exception:
            meta = {}
        edge_el = ET.SubElement(graph_el, "edge", {
            "id": f"e{edge_idx}",
            "source": row["source_id"],
            "target": row["target_id"],
        })
        edge_idx += 1
        def ed(key_id, val):
            d = ET.SubElement(edge_el, "data", {"key": key_id})
            d.text = str(val)
        ed("e_kind",       row["kind"])
        ed("e_weight",     row["weight"] or 1.0)
        ed("e_confidence", row["confidence"] or "INFERRED")
        ed("e_why",        meta.get("why", ""))
        ed("e_ctx",        meta.get("call_context", ""))

    # ---- write ----
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(str(output_path), encoding="utf-8", xml_declaration=True)
    return output_path
