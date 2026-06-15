import sqlite3
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# Words that carry no search signal in natural-language questions. Stripping
# them is what lets "how does authentication and session handling work" match
# the same nodes as "authentication session handling".
_QUERY_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "into", "is", "it", "of", "on", "or", "that", "the",
    "their", "them", "then", "there", "these", "this", "to", "use", "used",
    "uses", "what", "when", "where", "which", "who", "why", "will", "with",
    "work", "works", "working",
})

_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_RE = re.compile(r"\w+")


def split_identifier(name: str) -> str:
    """Break an identifier into lowercase search tokens.

    "AuthMiddleware" -> "auth middleware", "verify_jwt_token" ->
    "verify jwt token". Indexed alongside the raw name so a query for
    "middleware" can reach camelCase symbols whose FTS token would
    otherwise be the single word "authmiddleware".
    """
    tokens: List[str] = []
    seen = set()
    for part in re.split(r"[^0-9A-Za-z]+", name or ""):
        if not part:
            continue
        for tok in _CAMEL_SPLIT_RE.split(part):
            tok = tok.lower()
            if tok and tok not in seen:
                seen.add(tok)
                tokens.append(tok)
    return " ".join(tokens)


def tokenize_query(query: str) -> List[str]:
    """Split a natural-language question into searchable terms.

    Drops stopwords and splits camelCase/snake_case so "how does
    AuthMiddleware work" yields ["auth", "middleware", "authmiddleware"].
    If every word is a stopword, falls back to the raw words so short
    queries like "is" still search something.
    """
    raw_words = [w.lower() for w in _WORD_RE.findall(query)]
    terms: List[str] = []
    seen = set()
    for w in raw_words:
        if w in _QUERY_STOPWORDS:
            continue
        candidates = [w]
        split = split_identifier(w)
        if split and split != w:
            candidates.extend(split.split())
        for c in candidates:
            if len(c) >= 2 and c not in seen:
                seen.add(c)
                terms.append(c)
    if not terms:
        terms = [w for w in raw_words if w][:5]
    return terms


class Database:
    """SQLite connection manager and execution engine for RME."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = None
        self._fts_available = False
        # True when the nodes table has the name_tokens column (migration 006).
        # Older DBs keep working through legacy code paths until re-indexed.
        self._has_name_tokens = False

    def connect(self):
        """Establishes connection to the SQLite database."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._enable_pragmas()
        self._detect_capabilities()

    def _detect_capabilities(self):
        """Probe schema features so read paths degrade gracefully on old DBs."""
        try:
            cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(nodes)")}
            self._has_name_tokens = "name_tokens" in cols
        except sqlite3.OperationalError:
            self._has_name_tokens = False
        # The FTS table may already exist from a previous run even if this
        # session never calls run_migrations (most CLI commands don't).
        try:
            row = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nodes_fts'"
            ).fetchone()
            self._fts_available = bool(row)
        except sqlite3.OperationalError:
            self._fts_available = False

    def _enable_pragmas(self):
        """Enable performance optimizations and foreign keys."""
        cursor = self.conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")
        cursor.execute("PRAGMA journal_mode = WAL;")  # Write-Ahead Logging for speed
        cursor.execute("PRAGMA synchronous = NORMAL;")
        self.conn.commit()

    def close(self):
        if self.conn:
            self.conn.close()

    def execute(self, query: str, params: tuple = ()) -> sqlite3.Cursor:
        return self.conn.execute(query, params)

    def executemany(self, query: str, params_list: List[tuple]) -> sqlite3.Cursor:
        return self.conn.executemany(query, params_list)

    def commit(self):
        self.conn.commit()

    def run_migrations(self, migrations_dir: Path):
        """Runs SQL migration files, tracking which have been applied.

        001_initial.sql is always re-run (fully idempotent via IF NOT EXISTS).
        All other migrations run exactly once, recorded in schema_migrations.
        """
        if not self.conn:
            self.connect()

        # Ensure tracking table exists before processing any migration
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS schema_migrations (
                filename TEXT PRIMARY KEY,
                applied_at TEXT DEFAULT (datetime('now'))
            )
        ''')
        self.conn.commit()

        migration_files = sorted(migrations_dir.glob("*.sql"))
        for file in migration_files:
            filename = file.name

            if filename != "001_initial.sql":
                cursor = self.conn.execute(
                    "SELECT 1 FROM schema_migrations WHERE filename = ?", (filename,)
                )
                if cursor.fetchone():
                    continue  # Already applied

            sql_script = file.read_text(encoding="utf-8")
            self.conn.executescript(sql_script)

            if filename != "001_initial.sql":
                self.conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (filename) VALUES (?)",
                    (filename,)
                )
                self.conn.commit()

        self.commit()
        self._setup_fts()

    def _setup_fts(self):
        """Creates the FTS5 full-text search virtual table and sync triggers.

        Indexes three columns: name, name_tokens (split camelCase/snake_case
        fragments, migration 006), and raw_source. Gracefully skips if FTS5 is
        not compiled into this SQLite build. Safe to call multiple times.
        """
        self._detect_capabilities()
        if not self._has_name_tokens:
            # Pre-006 schema (shouldn't happen after run_migrations, but be safe).
            return self._setup_fts_legacy()
        fts_sql = [
            # FTS5 virtual table backed by the nodes table
            """CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts
               USING fts5(name, name_tokens, raw_source,
                          content='nodes', content_rowid='rowid')""",

            # Keep FTS index in sync with nodes via triggers
            """CREATE TRIGGER IF NOT EXISTS nodes_fts_ai
               AFTER INSERT ON nodes BEGIN
                 INSERT INTO nodes_fts(rowid, name, name_tokens, raw_source)
                 VALUES (new.rowid, new.name, COALESCE(new.name_tokens, ''),
                         COALESCE(new.raw_source, ''));
               END""",

            """CREATE TRIGGER IF NOT EXISTS nodes_fts_au
               AFTER UPDATE ON nodes BEGIN
                 INSERT INTO nodes_fts(nodes_fts, rowid, name, name_tokens, raw_source)
                 VALUES ('delete', old.rowid, old.name, COALESCE(old.name_tokens, ''),
                         COALESCE(old.raw_source, ''));
                 INSERT INTO nodes_fts(rowid, name, name_tokens, raw_source)
                 VALUES (new.rowid, new.name, COALESCE(new.name_tokens, ''),
                         COALESCE(new.raw_source, ''));
               END""",

            """CREATE TRIGGER IF NOT EXISTS nodes_fts_ad
               AFTER DELETE ON nodes BEGIN
                 INSERT INTO nodes_fts(nodes_fts, rowid, name, name_tokens, raw_source)
                 VALUES ('delete', old.rowid, old.name, COALESCE(old.name_tokens, ''),
                         COALESCE(old.raw_source, ''));
               END""",
        ]
        try:
            # NOTE: COUNT(*) on an external-content FTS table proxies the
            # content table, so a "row count" comparison can NEVER detect an
            # empty/stale index. Track creation explicitly and verify with
            # FTS5's own integrity-check instead.
            existed = bool(self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nodes_fts'"
            ).fetchone())
            for stmt in fts_sql:
                self.conn.execute(stmt)

            # Repair the index BEFORE any writes that would fire the sync
            # triggers — trigger 'delete' ops against a desynced index raise
            # "database disk image is malformed".
            needs_rebuild = not existed
            if not needs_rebuild:
                try:
                    self.conn.execute(
                        "INSERT INTO nodes_fts(nodes_fts, rank) "
                        "VALUES('integrity-check', 1)"
                    )
                except sqlite3.DatabaseError:
                    needs_rebuild = True
            if needs_rebuild:
                self.conn.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild')")

            # Backfill name_tokens for rows that predate migration 006 so
            # camelCase/snake_case fragment search covers the whole graph.
            # Runs after the rebuild: the triggers this fires need a healthy
            # index, and they keep it in sync with the new token values.
            null_rows = self.conn.execute(
                "SELECT id, name FROM nodes WHERE name_tokens IS NULL"
            ).fetchall()
            if null_rows:
                self.conn.executemany(
                    "UPDATE nodes SET name_tokens = ? WHERE id = ?",
                    [(split_identifier(r["name"]), r["id"]) for r in null_rows],
                )
            self.conn.commit()
            self._fts_available = True
        except sqlite3.OperationalError:
            # FTS5 not compiled into this SQLite build — search falls back to LIKE
            self._fts_available = False

    def _setup_fts_legacy(self):
        """Two-column FTS for DBs that predate migration 006."""
        fts_sql = [
            """CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts
               USING fts5(name, raw_source, content='nodes', content_rowid='rowid')""",
            """CREATE TRIGGER IF NOT EXISTS nodes_fts_ai
               AFTER INSERT ON nodes BEGIN
                 INSERT INTO nodes_fts(rowid, name, raw_source)
                 VALUES (new.rowid, new.name, COALESCE(new.raw_source, ''));
               END""",
            """CREATE TRIGGER IF NOT EXISTS nodes_fts_au
               AFTER UPDATE ON nodes BEGIN
                 INSERT INTO nodes_fts(nodes_fts, rowid, name, raw_source)
                 VALUES ('delete', old.rowid, old.name, COALESCE(old.raw_source, ''));
                 INSERT INTO nodes_fts(rowid, name, raw_source)
                 VALUES (new.rowid, new.name, COALESCE(new.raw_source, ''));
               END""",
            """CREATE TRIGGER IF NOT EXISTS nodes_fts_ad
               AFTER DELETE ON nodes BEGIN
                 INSERT INTO nodes_fts(nodes_fts, rowid, name, raw_source)
                 VALUES ('delete', old.rowid, old.name, COALESCE(old.raw_source, ''));
               END""",
        ]
        try:
            for stmt in fts_sql:
                self.conn.execute(stmt)
            self.conn.commit()
            self._fts_available = True
        except sqlite3.OperationalError:
            self._fts_available = False

    def search_nodes(self, query: str, limit: int = 15) -> List[Dict[str, Any]]:
        """Search the graph the way an agent asks questions.

        Natural-language queries are tokenized (stopwords dropped, camelCase /
        snake_case split) and OR-joined for FTS5 — every term is a prefix
        match, terms are optional, and BM25 supplies IDF weighting so rare
        identifiers outrank common words. Candidates are then re-ranked by:

          * how many distinct query terms hit the node's NAME (not just body),
          * architectural weight (god nodes / betweenness centrality),
          * BM25 relevance with name weighted over name_tokens over source.

        Each result carries the semantic `purpose`/`criticality` (when
        enrichment has run) and `line_end`, so callers can render pointers an
        agent can act on without another query. Falls back to LIKE when FTS5
        is unavailable.
        """
        terms = tokenize_query(query)
        seen_ids: set = set()
        results: List[Dict[str, Any]] = []

        if self._fts_available and terms:
            # OR-join: terms are optional, prefix-starred. The old version
            # space-joined terms, which FTS5 treats as implicit AND — any
            # multi-word natural-language question returned 0 results.
            fts_query = " OR ".join(t + "*" for t in terms)
            if self._has_name_tokens:
                sql = '''
                    SELECT n.id, n.kind, n.name, n.file_path,
                           n.line_start, n.line_end,
                           COALESCE(n.name_tokens, '') AS name_tokens,
                           bm25(nodes_fts, 8.0, 5.0, 1.0) AS bm25_score,
                           COALESCE(ns.betweenness, 0.0) AS betweenness,
                           COALESCE(ns.is_god_node, 0)   AS is_god_node,
                           sc.purpose, sc.criticality
                    FROM nodes_fts
                    JOIN nodes n ON nodes_fts.rowid = n.rowid
                    LEFT JOIN node_stats ns ON ns.node_id = n.id
                    LEFT JOIN semantic_cache sc ON sc.node_id = n.id
                    WHERE nodes_fts MATCH ?
                    ORDER BY bm25_score
                    LIMIT ?
                '''
            else:
                sql = '''
                    SELECT n.id, n.kind, n.name, n.file_path,
                           n.line_start, n.line_end,
                           '' AS name_tokens,
                           bm25(nodes_fts, 8.0, 1.0) AS bm25_score,
                           COALESCE(ns.betweenness, 0.0) AS betweenness,
                           COALESCE(ns.is_god_node, 0)   AS is_god_node,
                           sc.purpose, sc.criticality
                    FROM nodes_fts
                    JOIN nodes n ON nodes_fts.rowid = n.rowid
                    LEFT JOIN node_stats ns ON ns.node_id = n.id
                    LEFT JOIN semantic_cache sc ON sc.node_id = n.id
                    WHERE nodes_fts MATCH ?
                    ORDER BY bm25_score
                    LIMIT ?
                '''
            try:
                # Over-fetch so the re-rank has real candidates to demote.
                cursor = self.conn.execute(sql, (fts_query, max(limit * 4, 40)))
                candidates = [dict(row) for row in cursor.fetchall()]
                for d in candidates:
                    name_blob = f"{d['name']} {d['name_tokens']}".lower()
                    path_blob = (d["file_path"] or "").lower()
                    name_hits = sum(1 for t in terms if t in name_blob)
                    path_hits = sum(1 for t in terms if t in path_blob)
                    # bm25 is negative (lower = better); flip to a small
                    # positive contribution so it breaks ties, not dominates.
                    relevance = -float(d.pop("bm25_score") or 0.0)
                    d["_score"] = (
                        name_hits * 10.0
                        + path_hits * 2.0
                        + (6.0 if d.get("is_god_node") else 0.0)
                        + min(float(d.get("betweenness") or 0.0) * 100.0, 4.0)
                        + min(relevance, 8.0)
                    )
                candidates.sort(key=lambda d: -d["_score"])
                for d in candidates:
                    d.pop("_score", None)
                    d.pop("name_tokens", None)
                    if d["id"] not in seen_ids:
                        seen_ids.add(d["id"])
                        results.append(d)
                    if len(results) >= limit:
                        break
            except sqlite3.OperationalError:
                pass  # FTS error — fall through to LIKE only

        # Always also search file_path via LIKE (FTS5 doesn't index it),
        # and use LIKE as the sole strategy when FTS5 is unavailable.
        # Per-term LIKE so multi-word questions still surface path matches.
        like_terms = terms[:4] or [query]
        for term in like_terms:
            if len(results) >= limit:
                break
            pattern = f"%{term}%"
            cursor = self.conn.execute('''
                SELECT n.id, n.kind, n.name, n.file_path,
                       n.line_start, n.line_end,
                       sc.purpose, sc.criticality
                FROM nodes n
                LEFT JOIN semantic_cache sc ON sc.node_id = n.id
                WHERE n.name LIKE ? OR n.file_path LIKE ?
                ORDER BY
                    CASE WHEN n.name LIKE ? THEN 0 ELSE 1 END,
                    n.name
                LIMIT ?
            ''', (pattern, pattern, pattern, limit))
            for row in cursor.fetchall():
                d = dict(row)
                if d['id'] not in seen_ids:
                    seen_ids.add(d['id'])
                    results.append(d)

        return results[:limit]

    # --- Graph-level metadata (key/value) ---

    def set_meta(self, key: str, value: str):
        """Upsert a graph-level metadata value (e.g. build commit)."""
        self.execute(
            """INSERT INTO graph_meta (key, value, updated_at)
               VALUES (?, ?, datetime('now'))
               ON CONFLICT(key) DO UPDATE SET
                   value=excluded.value, updated_at=datetime('now')""",
            (key, value),
        )
        self.commit()

    def get_meta(self, key: str) -> Optional[str]:
        """Return a graph-level metadata value, or None if unset/unavailable."""
        try:
            row = self.execute(
                "SELECT value FROM graph_meta WHERE key = ?", (key,)
            ).fetchone()
        except sqlite3.OperationalError:
            return None  # graph_meta table not present (pre-migration db)
        return row["value"] if row else None

    # --- Utility Methods for Hybrid JSON Data ---

    @staticmethod
    def serialize_metadata(data: Optional[Dict[str, Any]]) -> Optional[str]:
        if data is None:
            return None
        return json.dumps(data)

    @staticmethod
    def deserialize_metadata(json_str: Optional[str]) -> Dict[str, Any]:
        if not json_str:
            return {}
        return json.loads(json_str)

    # --- Core Upsert Methods ---

    def upsert_node(self, node_id: str, kind: str, name: str, file_path: str,
                    language: str, line_start: int, line_end: int, content_hash: str,
                    raw_source: str, metadata: Optional[Dict[str, Any]] = None):
        """Upsert a node into the database."""
        meta_str = self.serialize_metadata(metadata)
        if self._has_name_tokens:
            self.execute('''
                INSERT INTO nodes (id, kind, name, name_tokens, file_path, language, line_start, line_end, content_hash, raw_source, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    kind=excluded.kind,
                    name=excluded.name,
                    name_tokens=excluded.name_tokens,
                    file_path=excluded.file_path,
                    language=excluded.language,
                    line_start=excluded.line_start,
                    line_end=excluded.line_end,
                    content_hash=excluded.content_hash,
                    raw_source=excluded.raw_source,
                    metadata=excluded.metadata,
                    updated_at=datetime('now')
            ''', (node_id, kind, name, split_identifier(name), file_path, language,
                  line_start, line_end, content_hash, raw_source, meta_str))
            return
        self.execute('''
            INSERT INTO nodes (id, kind, name, file_path, language, line_start, line_end, content_hash, raw_source, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                kind=excluded.kind,
                name=excluded.name,
                file_path=excluded.file_path,
                language=excluded.language,
                line_start=excluded.line_start,
                line_end=excluded.line_end,
                content_hash=excluded.content_hash,
                raw_source=excluded.raw_source,
                metadata=excluded.metadata,
                updated_at=datetime('now')
        ''', (node_id, kind, name, file_path, language, line_start, line_end, content_hash, raw_source, meta_str))

    def upsert_edge(self, source_id: str, target_id: str, kind: str,
                    weight: float = 1.0, metadata: Optional[Dict[str, Any]] = None,
                    confidence: str = 'EXTRACTED'):
        """Upsert an edge into the database.

        confidence: 'EXTRACTED' (proven by AST), 'INFERRED' (heuristic),
                    or 'AMBIGUOUS' (semantic guess).
        """
        meta_str = self.serialize_metadata(metadata)
        self.execute('''
            INSERT INTO edges (source_id, target_id, kind, weight, metadata, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id, target_id, kind) DO UPDATE SET
                weight=excluded.weight,
                metadata=excluded.metadata,
                confidence=excluded.confidence,
                created_at=datetime('now')
        ''', (source_id, target_id, kind, weight, meta_str, confidence))
