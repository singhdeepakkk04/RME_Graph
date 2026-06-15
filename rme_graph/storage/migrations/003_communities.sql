-- Stores Louvain community assignments for each node.
-- Populated by `rme cluster` (also auto-run at end of `rme index`).
-- Truncated and rebuilt on every cluster run so it stays fresh.
CREATE TABLE IF NOT EXISTS node_communities (
    node_id    TEXT PRIMARY KEY REFERENCES nodes(id) ON DELETE CASCADE,
    community_id INTEGER NOT NULL,
    computed_at  TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_communities_id ON node_communities(community_id);
