"""Community detection with Leiden → Infomap → Louvain fallback chain.

Algorithm selection:
  1. Leiden   (leidenalg + igraph) — best partition quality, connected-community guarantee
  2. Infomap  (infomap)            — directed-graph-aware, uses random-walk information theory
  3. Louvain  (networkx)           — always available, good baseline

Quality metrics computed after every run:
  - Betweenness centrality + PageRank per node (stored in node_stats)
  - Cohesion / coupling / modularity per community (stored in community_stats)
  - God-node flag: top-5% by betweenness centrality
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import networkx as nx
from networkx.algorithms.community import louvain_communities

from rme_graph.storage.db import Database

# ---------------------------------------------------------------------------
# Optional algorithm availability
# ---------------------------------------------------------------------------

try:
    import leidenalg as _leidenalg   # type: ignore
    import igraph as _igraph          # type: ignore
    _LEIDEN_AVAILABLE = True
except ImportError:
    _LEIDEN_AVAILABLE = False

try:
    import infomap as _infomap_module  # type: ignore
    _INFOMAP_AVAILABLE = True
except ImportError:
    _INFOMAP_AVAILABLE = False


class CommunityDetector:
    """Detects structural communities in the code graph.

    Parameters
    ----------
    db:
        Open Database connection.
    algorithm:
        'auto' tries Leiden → Infomap → Louvain in order.
        'leiden', 'infomap', 'louvain' forces a specific algorithm
        (falls back gracefully if the library is not installed).
    resolution:
        Resolution parameter passed to the clustering algorithm.
        Values > 1.0 produce more (smaller) communities; < 1.0 fewer (larger) ones.
    max_community_size:
        Communities larger than this are recursively split.
        Set to 0 to disable splitting.
    seed:
        Random seed for reproducibility.
    """

    def __init__(
        self,
        db: Database,
        algorithm: str = 'auto',
        resolution: float = 1.0,
        max_community_size: int = 0,
        seed: int = 42,
    ):
        self.db = db
        self.algorithm = algorithm
        self.resolution = resolution
        self.max_community_size = max_community_size
        self.seed = seed
        self._used_algorithm: str = 'unknown'

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self) -> Dict[str, int]:
        """Run community detection and persist all results.

        Returns {node_id: community_id}. Empty dict if graph has < 2 nodes.
        """
        # Load the directed graph once; derive the undirected view from it.
        # This avoids two full passes over the nodes+edges tables.
        G_directed   = self._load_graph(directed=True)
        G_undirected = G_directed.to_undirected()

        if G_undirected.number_of_nodes() < 2:
            return {}

        # ── Step 1: community assignment ──
        algo = self._select_algorithm()
        if algo == 'leiden':
            node_to_community = self._run_leiden(G_undirected)
        elif algo == 'infomap':
            node_to_community = self._run_infomap(G_directed)
        else:
            node_to_community = self._run_louvain(G_undirected)
        self._used_algorithm = algo

        # ── Step 2: optional oversized-community splitting ──
        if self.max_community_size > 0:
            node_to_community = self._split_oversized(
                G_undirected, node_to_community, self.max_community_size
            )

        # ── Step 3: compute quality metrics ──
        node_stats = self._compute_node_stats(G_directed, node_to_community)
        community_stats = self._compute_community_quality(
            G_undirected, node_to_community, algo
        )

        # ── Step 4: persist everything ──
        self._persist_communities(node_to_community)
        self._persist_node_stats(node_stats)
        self._persist_community_stats(community_stats)

        return node_to_community

    def summary(self) -> List[Tuple[int, int, float, float, str]]:
        """Return (community_id, members, cohesion, coupling, algorithm) sorted by size."""
        cursor = self.db.execute('''
            SELECT cs.community_id, cs.member_count, cs.cohesion,
                   cs.coupling, cs.algorithm
            FROM community_stats cs
            ORDER BY cs.member_count DESC
        ''')
        return [
            (r['community_id'], r['member_count'],
             r['cohesion'], r['coupling'], r['algorithm'])
            for r in cursor.fetchall()
        ]

    def members(self, community_id: int) -> List[Dict]:
        """Return all nodes in a community with their stats."""
        cursor = self.db.execute('''
            SELECT n.id, n.kind, n.name, n.file_path,
                   COALESCE(ns.betweenness, 0.0) AS betweenness,
                   COALESCE(ns.pagerank,    0.0) AS pagerank,
                   COALESCE(ns.is_god_node, 0)   AS is_god_node
            FROM node_communities nc
            JOIN nodes n ON nc.node_id = n.id
            LEFT JOIN node_stats ns ON ns.node_id = n.id
            WHERE nc.community_id = ?
            ORDER BY ns.betweenness DESC NULLS LAST, n.name
        ''', (community_id,))
        return [dict(r) for r in cursor.fetchall()]

    def god_nodes(self, limit: int = 10) -> List[Dict]:
        """Return top-N nodes by betweenness centrality (god nodes)."""
        cursor = self.db.execute('''
            SELECT n.id, n.kind, n.name, n.file_path,
                   ns.betweenness, ns.pagerank, ns.degree,
                   nc.community_id
            FROM node_stats ns
            JOIN nodes n ON ns.node_id = n.id
            LEFT JOIN node_communities nc ON nc.node_id = n.id
            WHERE ns.is_god_node = 1
            ORDER BY ns.betweenness DESC
            LIMIT ?
        ''', (limit,))
        return [dict(r) for r in cursor.fetchall()]

    def surprising_connections(self, limit: int = 20) -> List[Dict]:
        """Return cross-community edges sorted by source-node betweenness.

        These are the architectural bridges — high-betweenness nodes whose
        edges cross community boundaries.
        """
        cursor = self.db.execute('''
            SELECT e.source_id, e.target_id, e.kind, e.confidence,
                   nc_src.community_id AS src_community,
                   nc_tgt.community_id AS tgt_community,
                   COALESCE(ns.betweenness, 0.0) AS src_betweenness
            FROM edges e
            JOIN node_communities nc_src ON nc_src.node_id = e.source_id
            JOIN node_communities nc_tgt ON nc_tgt.node_id = e.target_id
            LEFT JOIN node_stats ns ON ns.node_id = e.source_id
            WHERE nc_src.community_id != nc_tgt.community_id
              AND e.kind NOT IN ('IMPORTS')
            ORDER BY src_betweenness DESC
            LIMIT ?
        ''', (limit,))
        return [dict(r) for r in cursor.fetchall()]

    @property
    def used_algorithm(self) -> str:
        return self._used_algorithm

    # ------------------------------------------------------------------
    # Algorithm selection
    # ------------------------------------------------------------------

    def _select_algorithm(self) -> str:
        pref = self.algorithm

        if pref in ('leiden', 'auto') and _LEIDEN_AVAILABLE:
            return 'leiden'
        if pref in ('infomap', 'auto') and _INFOMAP_AVAILABLE:
            return 'infomap'
        return 'louvain'

    # ------------------------------------------------------------------
    # Graph loading
    # ------------------------------------------------------------------

    def _load_graph(self, directed: bool = False) -> nx.Graph:
        G = nx.DiGraph() if directed else nx.Graph()

        # Track the set of real nodes. Edges may reference "phantom" targets that
        # have no row in `nodes` (e.g. IMPORTS → python:module:os, or INFERRED
        # inheritance targets). Letting nx.add_edge implicitly create those would
        # put non-existent IDs into the partition and later violate the
        # node_communities → nodes foreign key. So we skip edges whose endpoints
        # are not both real nodes.
        valid_nodes = set()
        cursor = self.db.execute("SELECT id FROM nodes")
        for row in cursor.fetchall():
            valid_nodes.add(row['id'])
            G.add_node(row['id'])

        cursor = self.db.execute(
            "SELECT source_id, target_id, weight FROM edges "
            "WHERE source_id != target_id"
        )
        for row in cursor.fetchall():
            src, tgt, w = row['source_id'], row['target_id'], row['weight'] or 1.0
            if src not in valid_nodes or tgt not in valid_nodes:
                continue
            if G.has_edge(src, tgt):
                G[src][tgt]['weight'] += w
            else:
                G.add_edge(src, tgt, weight=w)

        return G

    # ------------------------------------------------------------------
    # Community algorithms
    # ------------------------------------------------------------------

    def _run_louvain(self, G: nx.Graph) -> Dict[str, int]:
        communities = louvain_communities(
            G, weight='weight', resolution=self.resolution, seed=self.seed
        )
        return {node: cid for cid, members in enumerate(communities) for node in members}

    def _run_leiden(self, G: nx.Graph) -> Dict[str, int]:
        nodes = list(G.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}

        ig = _igraph.Graph(n=len(nodes), directed=False)
        ig.vs['name'] = nodes

        weights: List[float] = []
        for u, v, data in G.edges(data=True):
            ig.add_edge(node_idx[u], node_idx[v])
            weights.append(float(data.get('weight', 1.0)))

        if weights:
            ig.es['weight'] = weights

        partition = _leidenalg.find_partition(
            ig,
            _leidenalg.ModularityVertexPartition,
            weights='weight' if weights else None,
            n_iterations=-1,
            seed=self.seed,
            resolution_parameter=self.resolution,
        )

        return {
            nodes[i]: cid
            for cid, members in enumerate(partition)
            for i in members
        }

    def _run_infomap(self, G: nx.DiGraph) -> Dict[str, int]:
        nodes = list(G.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}
        idx_to_node = {i: n for n, i in node_idx.items()}

        im = _infomap_module.Infomap(
            "--directed --silent --num-trials 5",
        )
        for u, v, data in G.edges(data=True):
            im.add_link(node_idx[u], node_idx[v], data.get('weight', 1.0))

        im.run()

        result: Dict[str, int] = {}
        for node in im.tree:
            if node.is_leaf:
                n = idx_to_node.get(node.node_id)
                if n is not None:
                    result[n] = node.module_id - 1  # 0-indexed

        # Isolated nodes not visited by random walk get their own community
        next_cid = max(result.values(), default=-1) + 1
        for n in nodes:
            if n not in result:
                result[n] = next_cid
                next_cid += 1

        return result

    # ------------------------------------------------------------------
    # Oversized community splitting
    # ------------------------------------------------------------------

    def _split_oversized(
        self, G: nx.Graph, node_to_community: Dict[str, int], max_size: int
    ) -> Dict[str, int]:
        communities_by_id: Dict[int, set] = {}
        for node_id, cid in node_to_community.items():
            communities_by_id.setdefault(cid, set()).add(node_id)

        next_cid = max(communities_by_id) + 1
        result = dict(node_to_community)

        for cid, members in communities_by_id.items():
            if len(members) <= max_size:
                continue

            subgraph = G.subgraph(members).copy()
            if subgraph.number_of_edges() == 0:
                continue

            try:
                sub_parts = louvain_communities(
                    subgraph, weight='weight', seed=self.seed
                )
            except Exception:
                continue

            if len(sub_parts) <= 1:
                continue

            for i, sub_members in enumerate(sub_parts):
                new_cid = cid if i == 0 else next_cid + i - 1
                for n in sub_members:
                    result[n] = new_cid
            next_cid += len(sub_parts) - 1

        return result

    # ------------------------------------------------------------------
    # Quality metrics
    # ------------------------------------------------------------------

    def _compute_node_stats(
        self, G: nx.DiGraph, node_to_community: Dict[str, int]
    ) -> Dict[str, Dict]:
        # Betweenness on directed graph (most informative for code)
        try:
            betweenness = nx.betweenness_centrality(G, normalized=True, weight='weight')
        except Exception:
            betweenness = {n: 0.0 for n in G.nodes()}

        # PageRank
        try:
            pagerank = nx.pagerank(G, weight='weight', max_iter=200)
        except Exception:
            n_nodes = max(G.number_of_nodes(), 1)
            pagerank = {n: 1.0 / n_nodes for n in G.nodes()}

        degree     = dict(G.degree())
        in_degree  = dict(G.in_degree())
        out_degree = dict(G.out_degree())

        # Top-5% betweenness = god nodes
        values = sorted(betweenness.values())
        if values:
            top5_threshold = values[max(0, len(values) - max(1, len(values) // 20))]
        else:
            top5_threshold = 1.0
        god_set = {n for n, b in betweenness.items() if b >= top5_threshold and b > 0}

        return {
            node_id: {
                'degree':      degree.get(node_id, 0),
                'in_degree':   in_degree.get(node_id, 0),
                'out_degree':  out_degree.get(node_id, 0),
                'betweenness': round(betweenness.get(node_id, 0.0), 6),
                'pagerank':    round(pagerank.get(node_id, 0.0), 6),
                'is_god_node': 1 if node_id in god_set else 0,
            }
            for node_id in G.nodes()
        }

    def _compute_community_quality(
        self, G: nx.Graph, node_to_community: Dict[str, int], algorithm: str
    ) -> Dict[int, Dict]:
        communities_by_id: Dict[int, set] = {}
        for node_id, cid in node_to_community.items():
            communities_by_id.setdefault(cid, set()).add(node_id)

        # Overall partition modularity
        try:
            community_list = list(communities_by_id.values())
            modularity = nx.algorithms.community.quality.modularity(
                G, community_list, weight='weight'
            )
            modularity = round(modularity, 4)
        except Exception:
            modularity = 0.0

        stats: Dict[int, Dict] = {}
        for cid, members in communities_by_id.items():
            n = len(members)

            # Intra-community edges
            intra = sum(
                1 for u, v in G.edges()
                if u in members and v in members
            )
            max_intra = n * (n - 1) / 2 if n > 1 else 1
            cohesion = round(intra / max_intra, 4) if max_intra > 0 else 0.0

            # Cross-community edges
            total_incident = sum(
                1 for u, v in G.edges()
                if u in members or v in members
            )
            cross = total_incident - (2 * intra)  # undirected: each intra edge counted twice
            coupling = round(cross / total_incident, 4) if total_incident > 0 else 0.0

            stats[cid] = {
                'member_count': n,
                'cohesion':     cohesion,
                'coupling':     coupling,
                'algorithm':    algorithm,
                'modularity':   modularity,
            }

        return stats

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist_communities(self, node_to_community: Dict[str, int]) -> None:
        self.db.execute("DELETE FROM node_communities")
        rows = list(node_to_community.items())
        self.db.executemany(
            "INSERT INTO node_communities (node_id, community_id) VALUES (?, ?)", rows
        )
        self.db.commit()

    def _persist_node_stats(self, node_stats: Dict[str, Dict]) -> None:
        self.db.execute("DELETE FROM node_stats")
        rows = [
            (nid, s['degree'], s['in_degree'], s['out_degree'],
             s['betweenness'], s['pagerank'], s['is_god_node'])
            for nid, s in node_stats.items()
        ]
        self.db.executemany(
            """INSERT INTO node_stats
               (node_id, degree, in_degree, out_degree, betweenness, pagerank, is_god_node)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self.db.commit()

    def _persist_community_stats(self, community_stats: Dict[int, Dict]) -> None:
        self.db.execute("DELETE FROM community_stats")
        rows = [
            (cid, s['member_count'], s['cohesion'], s['coupling'],
             s['algorithm'], s['modularity'])
            for cid, s in community_stats.items()
        ]
        self.db.executemany(
            """INSERT INTO community_stats
               (community_id, member_count, cohesion, coupling, algorithm, modularity)
               VALUES (?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self.db.commit()
