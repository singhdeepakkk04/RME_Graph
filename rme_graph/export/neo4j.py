"""Neo4j Cypher export — paste into Neo4j Browser or run via neo4j-admin."""

from __future__ import annotations
import json
import re
from pathlib import Path
from rme_graph.storage.db import Database

# Only allow identifier-safe characters in Cypher labels / relationship types.
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _esc(val: str) -> str:
    """Escape a string for embedding in a Cypher single-quoted string."""
    return val.replace("\\", "\\\\").replace("'", "\\'")


def export_neo4j(db: Database, output_path: Path) -> Path:
    """Write Cypher CREATE statements to *output_path*.

    Generates:
      - MERGE node statements with label = Kind (Function, Class, File, …)
      - MERGE relationship statements for every edge

    Safe to re-run: uses MERGE so repeated imports don't create duplicates.
    """
    lines = [
        "// RME Graph — Neo4j Cypher Import",
        "// Run in Neo4j Browser or: cypher-shell -f graph.cypher",
        "// Uses MERGE so safe to re-import without duplicating data.",
        "",
        "// --- Constraints (run once, ignore errors if already exist) ---",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Node) REQUIRE n.rme_id IS UNIQUE;",
        "",
        "// --- Nodes ---",
    ]

    node_cur = db.execute("""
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

    for row in node_cur.fetchall():
        label = row["kind"].capitalize()
        rme_id = _esc(row["id"])
        name = _esc(row["name"])
        file_path = _esc(row["file_path"] or "")
        language = _esc(row["language"] or "")
        purpose = _esc(row["purpose"] or "")
        lines.append(
            f"MERGE (n:Node:{label} {{rme_id: '{rme_id}'}}) "
            f"SET n.name = '{name}', "
            f"n.file_path = '{file_path}', "
            f"n.language = '{language}', "
            f"n.community = {row['community']}, "
            f"n.betweenness = {row['betweenness']:.6f}, "
            f"n.pagerank = {row['pagerank']:.6f}, "
            f"n.is_god_node = {'true' if row['is_god_node'] else 'false'}, "
            f"n.purpose = '{purpose}';"
        )

    lines += ["", "// --- Relationships ---"]

    edge_cur = db.execute("""
        SELECT source_id, target_id, kind, weight, confidence, metadata
        FROM edges
    """)

    for row in edge_cur.fetchall():
        try:
            meta = json.loads(row["metadata"] or "{}")
        except Exception:
            meta = {}

        src = _esc(row["source_id"])
        tgt = _esc(row["target_id"])
        kind = row["kind"].upper().replace("-", "_")
        weight = row["weight"] or 1.0
        confidence = _esc(row["confidence"] or "INFERRED")
        why = _esc(meta.get("why", ""))
        call_context = _esc(meta.get("call_context", ""))

        lines.append(
            f"MATCH (a:Node {{rme_id: '{src}'}}), (b:Node {{rme_id: '{tgt}'}}) "
            f"MERGE (a)-[r:{kind}]->(b) "
            f"SET r.weight = {weight:.4f}, "
            f"r.confidence = '{confidence}', "
            f"r.why = '{why}', "
            f"r.call_context = '{call_context}';"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def push_neo4j(db: Database, uri: str, user: str, password: str) -> dict:
    """Push the graph directly into a live Neo4j instance over the bolt protocol.

    Uses bound parameters (session.run(query, **params)) so semicolons, quotes,
    or any other characters in property values cannot break the Cypher or cause
    injection. Labels and relationship types are sanitized to identifier-safe
    characters because Neo4j does not allow parameterizing schema elements.

    Requires the optional `neo4j` driver package.
    """
    try:
        from neo4j import GraphDatabase  # type: ignore
    except ImportError:
        raise RuntimeError(
            "Live Neo4j push needs the 'neo4j' driver. Install with: pip install neo4j"
        )

    node_rows = db.execute("""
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
    """).fetchall()

    edge_rows = db.execute(
        "SELECT source_id, target_id, kind, weight, confidence, metadata FROM edges"
    ).fetchall()

    executed = 0
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session() as session:
            session.run(
                "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Node) REQUIRE n.rme_id IS UNIQUE"
            )
            executed += 1

            for row in node_rows:
                label = row["kind"].capitalize()
                if not _SAFE_IDENT_RE.match(label):
                    label = "Node"
                session.run(
                    f"MERGE (n:Node:{label} {{rme_id: $rme_id}}) "
                    "SET n.name=$name, n.file_path=$file_path, n.language=$language, "
                    "n.community=$community, n.betweenness=$betweenness, "
                    "n.pagerank=$pagerank, n.is_god_node=$is_god_node, n.purpose=$purpose",
                    rme_id=row["id"],
                    name=row["name"] or "",
                    file_path=row["file_path"] or "",
                    language=row["language"] or "",
                    community=int(row["community"]),
                    betweenness=float(row["betweenness"]),
                    pagerank=float(row["pagerank"]),
                    is_god_node=bool(row["is_god_node"]),
                    purpose=row["purpose"] or "",
                )
                executed += 1

            for row in edge_rows:
                try:
                    meta = json.loads(row["metadata"] or "{}")
                except Exception:
                    meta = {}
                kind = row["kind"].upper().replace("-", "_")
                if not _SAFE_IDENT_RE.match(kind):
                    kind = "RELATES_TO"
                session.run(
                    f"MATCH (a:Node {{rme_id: $src}}), (b:Node {{rme_id: $tgt}}) "
                    f"MERGE (a)-[r:{kind}]->(b) "
                    "SET r.weight=$weight, r.confidence=$confidence, "
                    "r.why=$why, r.call_context=$call_context",
                    src=row["source_id"],
                    tgt=row["target_id"],
                    weight=float(row["weight"] or 1.0),
                    confidence=row["confidence"] or "INFERRED",
                    why=meta.get("why", ""),
                    call_context=meta.get("call_context", ""),
                )
                executed += 1
    finally:
        driver.close()
    return {"statements": executed}
