-- Node-level graph metrics: degree, betweenness centrality, PageRank
-- Populated by CommunityDetector.detect() after each clustering run.
CREATE TABLE IF NOT EXISTS node_stats (
    node_id      TEXT PRIMARY KEY REFERENCES nodes(id) ON DELETE CASCADE,
    degree       INTEGER DEFAULT 0,
    in_degree    INTEGER DEFAULT 0,
    out_degree   INTEGER DEFAULT 0,
    betweenness  REAL    DEFAULT 0.0,
    pagerank     REAL    DEFAULT 0.0,
    is_god_node  INTEGER DEFAULT 0,   -- 1 = top-5% betweenness
    computed_at  TEXT    DEFAULT (datetime('now'))
);

-- Per-community quality metrics
CREATE TABLE IF NOT EXISTS community_stats (
    community_id  INTEGER PRIMARY KEY,
    member_count  INTEGER DEFAULT 0,
    cohesion      REAL    DEFAULT 0.0,   -- intra-edge density (0–1, higher = tighter)
    coupling      REAL    DEFAULT 0.0,   -- fraction of edges crossing boundary (0–1, lower = better)
    algorithm     TEXT    DEFAULT 'louvain',
    modularity    REAL    DEFAULT 0.0,   -- overall partition modularity (shared across communities)
    computed_at   TEXT    DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_node_stats_betweenness ON node_stats(betweenness DESC);
CREATE INDEX IF NOT EXISTS idx_node_stats_pagerank     ON node_stats(pagerank DESC);
CREATE INDEX IF NOT EXISTS idx_node_stats_god          ON node_stats(is_god_node);
