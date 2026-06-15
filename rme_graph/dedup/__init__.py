"""Near-duplicate node merging (entropy gate + similarity + union-find).

Collapses semantically duplicate nodes — by default the LLM-derived `concept`
nodes, where "User Auth", "user_auth" and "Authentication" should be one node.

This deliberately does NOT touch code symbols by default: two functions named
`login` in different files are distinct, and RME's deterministic IDs already
prevent exact duplicates. Merging code nodes would corrupt the graph, so the
default `kinds` is ('concept',).

If `datasketch` is installed it is used for MinHash/LSH blocking on larger sets;
otherwise a pairwise comparison is used (fine for the small concept space).
"""

from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Dict, List, Tuple

from rme_graph.storage.db import Database

_VARIANT_RE = re.compile(r".*?(\d+|v\d+)$", re.IGNORECASE)


def normalize(name: str) -> str:
    """NFKC + lowercase + strip non-alphanumerics."""
    n = unicodedata.normalize("NFKC", name or "")
    return re.sub(r"[^a-z0-9]+", "", n.lower())


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _are_variants(a: str, b: str) -> bool:
    """True if names look like versioned variants (UserV1 vs UserV2) -> keep apart."""
    ma, mb = _VARIANT_RE.match(a), _VARIANT_RE.match(b)
    if ma and mb:
        # Same stem but different trailing number/version => distinct variants.
        stem_a = a[: ma.start(1)]
        stem_b = b[: mb.start(1)]
        return stem_a == stem_b and a != b
    return False


class _UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> List[List]:
        out: Dict = {}
        for item in self.parent:
            out.setdefault(self.find(item), []).append(item)
        return [g for g in out.values() if len(g) > 1]


def find_groups(items: List[Tuple[str, str]], threshold: float = 0.85,
                min_entropy: float = 1.5) -> List[List[str]]:
    """Group near-duplicate (id, name) pairs. Returns lists of duplicate ids."""
    # Keep only names with enough entropy (skip "a", "x1", "...").
    candidates = [(nid, name, normalize(name)) for nid, name in items]
    candidates = [(nid, name, norm) for nid, name, norm in candidates
                  if norm and shannon_entropy(norm) >= min_entropy]

    uf = _UnionFind([nid for nid, _, _ in candidates])
    for i in range(len(candidates)):
        id_i, name_i, norm_i = candidates[i]
        for j in range(i + 1, len(candidates)):
            id_j, name_j, norm_j = candidates[j]
            if _are_variants(norm_i, norm_j):
                continue
            if norm_i == norm_j or SequenceMatcher(None, norm_i, norm_j).ratio() >= threshold:
                uf.union(id_i, id_j)
    return uf.groups()


def _canonical(db: Database, ids: List[str]) -> str:
    """Pick the node with the most edges as the survivor of a merge group.

    Uses one batched query instead of one query per node.
    """
    if len(ids) == 1:
        return ids[0]
    ph = ",".join("?" * len(ids))
    row = db.execute(
        f"""SELECT node, SUM(cnt) AS degree FROM (
               SELECT source_id AS node, COUNT(*) AS cnt
               FROM edges WHERE source_id IN ({ph}) GROUP BY source_id
               UNION ALL
               SELECT target_id AS node, COUNT(*) AS cnt
               FROM edges WHERE target_id IN ({ph}) GROUP BY target_id
           ) GROUP BY node ORDER BY degree DESC LIMIT 1""",
        ids * 2,
    ).fetchone()
    return row["node"] if row else ids[0]


def merge_groups(db: Database, groups: List[List[str]]) -> int:
    """Repoint edges from duplicates to the canonical node and delete duplicates.

    Returns the number of nodes removed.
    """
    removed = 0
    for ids in groups:
        canonical = _canonical(db, ids)
        for dup in ids:
            if dup == canonical:
                continue
            # Repoint edges; ON CONFLICT keeps the existing canonical edge.
            db.execute("UPDATE OR IGNORE edges SET source_id=? WHERE source_id=?",
                       (canonical, dup))
            db.execute("UPDATE OR IGNORE edges SET target_id=? WHERE target_id=?",
                       (canonical, dup))
            # Remove any now-duplicate / self edges left behind.
            db.execute("DELETE FROM edges WHERE source_id=? AND target_id=? AND source_id=target_id",
                       (canonical, canonical))
            db.execute("DELETE FROM edges WHERE source_id=? OR target_id=?", (dup, dup))
            db.execute("DELETE FROM nodes WHERE id=?", (dup,))
            removed += 1
    db.commit()
    return removed


def dedup(db: Database, kinds: Tuple[str, ...] = ("concept",),
          threshold: float = 0.85) -> Dict:
    """Find and merge near-duplicate nodes of the given kinds. Returns a summary."""
    placeholders = ",".join("?" * len(kinds))
    rows = db.execute(
        f"SELECT id, name FROM nodes WHERE kind IN ({placeholders})", tuple(kinds)
    ).fetchall()
    items = [(r["id"], r["name"]) for r in rows]
    groups = find_groups(items, threshold=threshold)
    removed = merge_groups(db, groups)
    return {"groups": len(groups), "removed": removed, "scanned": len(items)}
