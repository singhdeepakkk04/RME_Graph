-- Adds confidence scoring to edges.
-- Values: EXTRACTED (proven by AST), INFERRED (heuristic), AMBIGUOUS (semantic guess).
-- This migration is tracked in schema_migrations and runs exactly once.
ALTER TABLE edges ADD COLUMN confidence TEXT DEFAULT 'EXTRACTED';
