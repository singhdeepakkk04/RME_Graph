from collections import deque
from typing import List, Dict, Set
from rme_graph.storage.db import Database

class ImpactScorer:
    """Computes the blast radius of code changes using BFS graph traversal and historical metrics."""
    
    def __init__(self, db: Database, max_depth: int = 3, hub_percentile: int = 99):
        self.db = db
        self.max_depth = max_depth
        self.hub_percentile = hub_percentile
        self.hub_nodes: Set[str] = set()

    def _identify_hubs(self):
        """Identifies and suppresses top percentile hub nodes.

        hub_percentile=100 disables suppression entirely (no hubs).
        hub_percentile=99 suppresses nodes in the top 1% by degree.
        """
        if self.hub_percentile >= 100:
            self.hub_nodes = set()
            return

        cursor = self.db.execute('''
            SELECT node, COUNT(*) as degree FROM (
                SELECT source_id as node FROM edges
                UNION ALL
                SELECT target_id as node FROM edges
            ) GROUP BY node ORDER BY degree DESC
        ''')
        rows = cursor.fetchall()
        if not rows:
            return

        # Index of the first node that falls into the suppressed top percentile.
        # e.g. hub_percentile=99 → suppress top 1% → cut at idx = int(N * 0.01)
        n_suppress = max(1, int(len(rows) * (1 - self.hub_percentile / 100.0)))
        threshold_degree = rows[n_suppress - 1]['degree']

        self.hub_nodes = {r['node'] for r in rows if r['degree'] >= threshold_degree}

    def analyze_impact(self, changed_files: List[str]) -> Dict:
        self._identify_hubs()
        
        start_nodes = set()
        for f in changed_files:
            cur = self.db.execute("SELECT id FROM nodes WHERE file_path = ?", (f,))
            start_nodes.update(r['id'] for r in cur.fetchall())

        if not start_nodes:
            return {"changed_files": changed_files, "impacted": []}

        # BFS Queue: (node_id, depth)
        queue = deque((n, 0) for n in start_nodes)
        visited = set(start_nodes)
        
        impact_scores = {} 
        
        while queue:
            current, depth = queue.popleft()
            
            if depth > 0 and current not in self.hub_nodes:
                score = 1.0 / depth
                impact_scores[current] = max(impact_scores.get(current, 0), score)

            if depth >= self.max_depth:
                continue

            cur = self.db.execute('''
                SELECT target_id as neighbor FROM edges WHERE source_id = ?
                UNION
                SELECT source_id as neighbor FROM edges WHERE target_id = ?
            ''', (current, current))
            
            for row in cur.fetchall():
                neighbor = row['neighbor']
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))

        # Batch-fetch all node info in one query instead of N individual lookups.
        node_info_map: Dict[str, Dict] = {}
        if impact_scores:
            ph = ",".join("?" * len(impact_scores))
            node_rows = self.db.execute(
                f"SELECT id, file_path, name FROM nodes WHERE id IN ({ph})",
                list(impact_scores.keys()),
            ).fetchall()
            node_info_map = {r["id"]: {"file_path": r["file_path"], "name": r["name"]}
                             for r in node_rows}

        # Build co-change lookup for all impacted file paths in one query.
        cf_set = set(changed_files)
        cochange_map: Dict[str, float] = {}
        if changed_files:
            ph = ",".join("?" * len(changed_files))
            cc_rows = self.db.execute(
                f"SELECT file_a, file_b, conditional_score FROM co_change_scores "
                f"WHERE file_a IN ({ph}) OR file_b IN ({ph})",
                changed_files * 2,
            ).fetchall()
            for row in cc_rows:
                fa, fb, score = row["file_a"], row["file_b"], row["conditional_score"]
                other = fb if fa in cf_set else fa
                if score > cochange_map.get(other, 0.0):
                    cochange_map[other] = score

        results = []
        for node_id, struct_score in impact_scores.items():
            info = node_info_map.get(node_id)
            if not info:
                continue
            file_path = info["file_path"]
            name = info["name"]
            max_cochange = cochange_map.get(file_path, 0.0)
            final_score = struct_score + (max_cochange * 0.5)
            confidence = "HIGH" if final_score >= 0.8 else "MEDIUM" if final_score >= 0.4 else "LOW"
            results.append({
                "node_id": node_id,
                "name": name,
                "file": file_path,
                "score": round(final_score, 3),
                "confidence": confidence,
                "reason": f"Structural path depth + Cochange({round(max_cochange, 2)})"
            })

        results.sort(key=lambda x: x['score'], reverse=True)
        return {
            "changed_files": changed_files,
            "impacted": results
        }
