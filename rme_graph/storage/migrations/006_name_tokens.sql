-- 006: add name_tokens to nodes so camelCase/snake_case identifiers are
-- searchable by their fragments ("middleware" finds AuthMiddleware).
-- The old 2-column FTS table and its triggers are dropped here; the new
-- 3-column index is recreated and rebuilt by Database._setup_fts(), which
-- runs immediately after migrations.

ALTER TABLE nodes ADD COLUMN name_tokens TEXT;

DROP TRIGGER IF EXISTS nodes_fts_ai;
DROP TRIGGER IF EXISTS nodes_fts_au;
DROP TRIGGER IF EXISTS nodes_fts_ad;
DROP TABLE IF EXISTS nodes_fts;

-- Backfill: name_tokens for existing rows is left NULL here (SQLite has no
-- usable split function). Python backfills it lazily on the next upsert; the
-- FTS rebuild in _setup_fts indexes names immediately so search still works.
