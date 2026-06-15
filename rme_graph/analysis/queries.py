"""Pure read-only graph analysis helpers.

These back the new `god-nodes`, `stats`, `community`, `neighbors` and `path`
CLI commands and their MCP-tool equivalents. They never write to the database.

Design notes:
  * All table reads tolerate the analysis tables (node_stats / community_stats /
    node_communities) being empty — they exist after `rme init` (migrations
    003/004) but are only populated once `rme cluster` / `rme index` has run.
  * shortest_path loads the edge list once and runs a plain BFS in Python so we
    avoid pulling networkx into the lightweight MCP server process.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional

from rme_graph.storage.db import Database

# Kinds preferred when resolving an ambiguous name to a single node.
_RESOLVE_KIND_PRIORITY = {
    "function": 0, "method": 1, "class": 2, "struct": 2,
    "interface": 3, "type": 3, "trait": 3, "file": 4,
}


# ---------------------------------------------------------------------------
# God nodes
# ---------------------------------------------------------------------------

def god_nodes(db: Database, limit: int = 10) -> List[Dict[str, Any]]:
    """Top nodes by betweenness centrality (the architectural load-bearers).

    Falls back to highest-degree nodes when clustering has not been run yet
    (i.e. node_stats has no god-node flags), so the tool is still useful on a
    freshly indexed graph.
    """
    cursor = db.execute(
        """
        SELECT n.id, n.kind, n.name, n.file_path,
               ns.betweenness, ns.pagerank, ns.degree,
               nc.community_id
        FROM node_stats ns
        JOIN nodes n ON ns.node_id = n.id
        LEFT JOIN node_communities nc ON nc.node_id = n.id
        WHERE ns.is_god_node = 1
        ORDER BY ns.betweenness DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    if rows:
        return rows

    # Fallback: degree ranking computed directly from the edge list.
    cursor = db.execute(
        """
        SELECT node AS id, COUNT(*) AS degree FROM (
            SELECT source_id AS node FROM edges
            UNION ALL
            SELECT target_id AS node FROM edges
        ) GROUP BY node
        ORDER BY degree DESC
        LIMIT ?
        """,
        (limit,),
    )
    deg_rows = cursor.fetchall()
    results: List[Dict[str, Any]] = []
    for r in deg_rows:
        info = db.execute(
            "SELECT id, kind, name, file_path FROM nodes WHERE id = ?", (r["id"],)
        ).fetchone()
        if not info:
            continue
        d = dict(info)
        d.update({"betweenness": 0.0, "pagerank": 0.0,
                  "degree": r["degree"], "community_id": None})
        results.append(d)
    return results


# ---------------------------------------------------------------------------
# Graph statistics
# ---------------------------------------------------------------------------

def graph_stats(db: Database) -> Dict[str, Any]:
    """Summary counts for orienting an agent before it queries the graph."""
    def _count(sql: str, params: tuple = ()) -> int:
        row = db.execute(sql, params).fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def _group(sql: str) -> Dict[str, int]:
        return {row[0] or "(none)": int(row[1]) for row in db.execute(sql).fetchall()}

    total_nodes = _count("SELECT COUNT(*) FROM nodes")
    total_edges = _count("SELECT COUNT(*) FROM edges")

    nodes_by_kind = _group("SELECT kind, COUNT(*) FROM nodes GROUP BY kind ORDER BY 2 DESC")
    edges_by_kind = _group("SELECT kind, COUNT(*) FROM edges GROUP BY kind ORDER BY 2 DESC")
    confidence = _group("SELECT confidence, COUNT(*) FROM edges GROUP BY confidence")

    languages = sorted(
        row[0] for row in db.execute(
            "SELECT DISTINCT language FROM nodes "
            "WHERE language IS NOT NULL AND language != ''"
        ).fetchall()
        if row[0]
    )

    communities = _count("SELECT COUNT(*) FROM community_stats")
    god_node_count = _count("SELECT COUNT(*) FROM node_stats WHERE is_god_node = 1")
    files = _count("SELECT COUNT(*) FROM nodes WHERE kind = 'file'")

    return {
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "files": files,
        "languages": languages,
        "communities": communities,
        "god_nodes": god_node_count,
        "nodes_by_kind": nodes_by_kind,
        "edges_by_kind": edges_by_kind,
        "edge_confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Community membership
# ---------------------------------------------------------------------------

def community_members(db: Database, community_id: int) -> List[Dict[str, Any]]:
    """All nodes in a community, ordered by betweenness (most central first)."""
    cursor = db.execute(
        """
        SELECT n.id, n.kind, n.name, n.file_path,
               COALESCE(ns.betweenness, 0.0) AS betweenness,
               COALESCE(ns.pagerank,    0.0) AS pagerank,
               COALESCE(ns.is_god_node, 0)   AS is_god_node
        FROM node_communities nc
        JOIN nodes n ON nc.node_id = n.id
        LEFT JOIN node_stats ns ON ns.node_id = n.id
        WHERE nc.community_id = ?
        ORDER BY betweenness DESC, n.name
        """,
        (community_id,),
    )
    return [dict(r) for r in cursor.fetchall()]


# ---------------------------------------------------------------------------
# Neighbors
# ---------------------------------------------------------------------------

def neighbors(
    db: Database,
    node_id: str,
    relation: Optional[str] = None,
    direction: str = "both",
) -> Dict[str, Any]:
    """Direct (1-hop) neighbors of a node with edge kind and confidence.

    direction: 'out', 'in', or 'both'.
    relation:  optional edge-kind filter (e.g. 'CALLS').
    """
    outgoing: List[Dict[str, Any]] = []
    incoming: List[Dict[str, Any]] = []

    if direction in ("out", "both"):
        sql = (
            "SELECT e.target_id AS id, e.kind, e.weight, e.confidence, "
            "       n.name, n.file_path "
            "FROM edges e LEFT JOIN nodes n ON n.id = e.target_id "
            "WHERE e.source_id = ?"
        )
        params: tuple = (node_id,)
        if relation:
            sql += " AND e.kind = ?"
            params = (node_id, relation)
        outgoing = [dict(r) for r in db.execute(sql, params).fetchall()]

    if direction in ("in", "both"):
        sql = (
            "SELECT e.source_id AS id, e.kind, e.weight, e.confidence, "
            "       n.name, n.file_path "
            "FROM edges e LEFT JOIN nodes n ON n.id = e.source_id "
            "WHERE e.target_id = ?"
        )
        params = (node_id,)
        if relation:
            sql += " AND e.kind = ?"
            params = (node_id, relation)
        incoming = [dict(r) for r in db.execute(sql, params).fetchall()]

    return {"node_id": node_id, "outgoing": outgoing, "incoming": incoming}


# ---------------------------------------------------------------------------
# Node resolution + shortest path
# ---------------------------------------------------------------------------

def resolve_node(db: Database, term: str) -> Optional[Dict[str, Any]]:
    """Resolve a user-supplied term to a single node.

    Tries, in order: exact node-id, exact name, then substring match —
    preferring functions/methods/classes over files.
    """
    # Exact node id
    row = db.execute(
        "SELECT id, kind, name, file_path FROM nodes WHERE id = ?", (term,)
    ).fetchone()
    if row:
        return dict(row)

    # Exact name (kind-prioritized)
    rows = db.execute(
        "SELECT id, kind, name, file_path FROM nodes WHERE name = ?", (term,)
    ).fetchall()
    if not rows:
        # Substring match
        rows = db.execute(
            "SELECT id, kind, name, file_path FROM nodes WHERE name LIKE ? LIMIT 50",
            (f"%{term}%",),
        ).fetchall()
    if not rows:
        return None

    rows = sorted(
        (dict(r) for r in rows),
        key=lambda d: (_RESOLVE_KIND_PRIORITY.get(d["kind"], 9), len(d["name"])),
    )
    return rows[0]


def _build_adjacency(db: Database) -> Dict[str, List[tuple]]:
    """Undirected adjacency list: node -> [(neighbor, kind, direction), ...]."""
    adjacency: Dict[str, List[tuple]] = {}
    cursor = db.execute(
        "SELECT source_id, target_id, kind FROM edges WHERE source_id != target_id"
    )
    for src, tgt, kind in cursor.fetchall():
        adjacency.setdefault(src, []).append((tgt, kind, "->"))
        adjacency.setdefault(tgt, []).append((src, kind, "<-"))
    return adjacency


def shortest_path(
    db: Database,
    source_term: str,
    target_term: str,
    max_hops: int = 8,
) -> Dict[str, Any]:
    """Shortest relationship chain between two named concepts.

    Returns a dict with resolved source/target and an ordered list of hops,
    or an `error` key when a node can't be resolved / no path exists.
    """
    source = resolve_node(db, source_term)
    target = resolve_node(db, target_term)

    if source is None:
        return {"error": f"Could not resolve source: {source_term!r}"}
    if target is None:
        return {"error": f"Could not resolve target: {target_term!r}"}
    if source["id"] == target["id"]:
        return {"error": f"Source and target resolve to the same node: {source['name']!r}"}

    adjacency = _build_adjacency(db)

    # BFS tracking the edge taken into each node for path reconstruction.
    start, goal = source["id"], target["id"]
    visited = {start}
    # parent[node] = (prev_node, kind, direction)
    parent: Dict[str, tuple] = {}
    queue = deque([(start, 0)])
    found = False

    while queue:
        current, depth = queue.popleft()
        if current == goal:
            found = True
            break
        if depth >= max_hops:
            continue
        for neighbor, kind, direction in adjacency.get(current, ()):
            if neighbor not in visited:
                visited.add(neighbor)
                parent[neighbor] = (current, kind, direction)
                queue.append((neighbor, depth + 1))

    if not found and goal not in parent:
        return {
            "source": source, "target": target,
            "error": f"No path found within {max_hops} hops",
        }

    # Reconstruct the path from goal back to start.
    steps: List[Dict[str, Any]] = []
    node = goal
    while node != start:
        prev, kind, direction = parent[node]
        steps.append({"from": prev, "to": node, "kind": kind, "direction": direction})
        node = prev
    steps.reverse()

    return {
        "source": source,
        "target": target,
        "hops": len(steps),
        "path": steps,
    }


# ---------------------------------------------------------------------------
# Two-level query answers: pointer expansion + budgeted context packing
# ---------------------------------------------------------------------------

def expand_results(
    db: Database,
    node_ids: List[str],
    per_direction: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """1-hop neighborhood summaries for a handful of search hits.

    Gives an agent the local wiring of its top matches ("verify_token
    --[CALLS]--> decode_jwt, <--[CALLS]-- 6 endpoints") in one round-trip,
    so simple architecture questions are answerable without reading files.
    Returns {node_id: [edge summary dicts]} with at most ``per_direction``
    edges each way per node.
    """
    out: Dict[str, List[Dict[str, Any]]] = {}
    for nid in node_ids:
        edges: List[Dict[str, Any]] = []
        cur = db.execute(
            """SELECT e.kind, e.confidence, n.name, n.file_path, n.kind AS node_kind
               FROM edges e LEFT JOIN nodes n ON n.id = e.target_id
               WHERE e.source_id = ?
               ORDER BY e.weight DESC LIMIT ?""",
            (nid, per_direction),
        )
        for r in cur.fetchall():
            edges.append({
                "direction": "out", "kind": r["kind"],
                "name": r["name"], "file_path": r["file_path"],
                "node_kind": r["node_kind"], "confidence": r["confidence"],
            })
        cur = db.execute(
            """SELECT e.kind, e.confidence, n.name, n.file_path, n.kind AS node_kind
               FROM edges e LEFT JOIN nodes n ON n.id = e.source_id
               WHERE e.target_id = ?
               ORDER BY e.weight DESC LIMIT ?""",
            (nid, per_direction),
        )
        for r in cur.fetchall():
            edges.append({
                "direction": "in", "kind": r["kind"],
                "name": r["name"], "file_path": r["file_path"],
                "node_kind": r["node_kind"], "confidence": r["confidence"],
            })
        out[nid] = edges
    return out


def _estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) — good enough for budgeting."""
    return max(1, len(text) // 4) if text else 0


def pack_context(
    db: Database,
    question: str,
    token_budget: int = 4000,
    limit: int = 25,
) -> Dict[str, Any]:
    """Assemble the most relevant source snippets for a question, within a
    token budget the caller controls.

    This is the "one-shot" tool for agents: instead of query -> N reads, it
    returns ranked node sources concatenated until the budget is spent. God
    nodes and name matches rank first (same ordering as search_nodes), so
    the budget goes to load-bearing code, not noise.
    """
    token_budget = max(500, min(int(token_budget or 4000), 16000))
    hits = db.search_nodes(question, limit=limit)

    sections: List[Dict[str, Any]] = []
    spent = 0
    for h in hits:
        row = db.execute(
            "SELECT raw_source FROM nodes WHERE id = ?", (h["id"],)
        ).fetchone()
        source = (row["raw_source"] or "") if row else ""
        if not source.strip():
            continue
        header = (
            f"=== {h['file_path']}:{h.get('line_start', 0)}-{h.get('line_end', 0)}"
            f"  [{h['kind']}]  {h['name']} ==="
        )
        # purpose is LLM-generated; sanitize before embedding (see security).
        from rme_graph.security import sanitize_model_text
        purpose = sanitize_model_text(h.get("purpose"), 200)
        if purpose:
            header += f"\n# purpose (model-generated): {purpose}"
        cost = _estimate_tokens(header) + _estimate_tokens(source)
        if spent + cost > token_budget:
            # Try to fit a truncated version of the first oversized hit;
            # afterwards stop — later hits are lower-ranked anyway.
            remaining = token_budget - spent - _estimate_tokens(header)
            if remaining > 200 and not sections:
                source = source[: remaining * 4]
                cost = _estimate_tokens(header) + _estimate_tokens(source)
            else:
                break
        sections.append({
            "id": h["id"], "file_path": h["file_path"],
            "line_start": h.get("line_start", 0), "line_end": h.get("line_end", 0),
            "kind": h["kind"], "name": h["name"],
            "text": f"{header}\n{source}",
        })
        spent += cost
        if spent >= token_budget:
            break

    return {
        "question": question,
        "token_budget": token_budget,
        "estimated_tokens": spent,
        "sections": sections,
        "text": "\n\n".join(s["text"] for s in sections),
    }
