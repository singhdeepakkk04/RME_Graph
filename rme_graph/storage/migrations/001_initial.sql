-- Core graph nodes
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    language TEXT,
    line_start INTEGER,
    line_end INTEGER,
    content_hash TEXT NOT NULL,
    raw_source TEXT,
    metadata TEXT,              -- JSON column for unstructured data
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);

-- Relationships between nodes
CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    weight REAL DEFAULT 1.0,
    metadata TEXT,              -- JSON column for unstructured edge parameters
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(source_id, target_id, kind)
);

-- File index for incremental runs
CREATE TABLE IF NOT EXISTS file_manifest (
    path TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    last_indexed TEXT DEFAULT (datetime('now')),
    extraction_status TEXT DEFAULT 'PENDING'
);

-- LLM semantic enrichment cache
CREATE TABLE IF NOT EXISTS semantic_cache (
    node_id TEXT PRIMARY KEY REFERENCES nodes(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    domain TEXT,
    purpose TEXT,
    criticality TEXT,
    side_effects TEXT,
    enriched_at TEXT DEFAULT (datetime('now'))
);

-- Git commit log
CREATE TABLE IF NOT EXISTS git_commits (
    hash TEXT PRIMARY KEY,
    message TEXT,
    author TEXT,
    committed_at TEXT,
    files_changed TEXT NOT NULL  -- JSON array of file paths
);

-- Pairwise co-change scores
CREATE TABLE IF NOT EXISTS co_change_scores (
    file_a TEXT NOT NULL,
    file_b TEXT NOT NULL,
    raw_count INTEGER DEFAULT 0,
    conditional_score REAL,
    last_computed TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (file_a, file_b)
);

-- Indexes for blazing fast graph traversal
CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
CREATE INDEX IF NOT EXISTS idx_edges_kind ON edges(kind);
CREATE INDEX IF NOT EXISTS idx_nodes_file_path ON nodes(file_path);
CREATE INDEX IF NOT EXISTS idx_nodes_kind ON nodes(kind);
CREATE INDEX IF NOT EXISTS idx_co_change_score ON co_change_scores(conditional_score DESC);
CREATE INDEX IF NOT EXISTS idx_semantic_hash ON semantic_cache(content_hash);

-- Migration tracking: prevents re-running non-idempotent migrations
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename TEXT PRIMARY KEY,
    applied_at TEXT DEFAULT (datetime('now'))
);
