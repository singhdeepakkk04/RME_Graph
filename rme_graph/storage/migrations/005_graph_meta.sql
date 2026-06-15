-- Key/value store for graph-level metadata (build commit, build time, ...).
-- Used by `rme report` to show graph freshness relative to git HEAD.
CREATE TABLE IF NOT EXISTS graph_meta (
    key        TEXT PRIMARY KEY,
    value      TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);
