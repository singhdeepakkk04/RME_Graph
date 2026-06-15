import os
import json
import hashlib
from pathlib import Path
from typing import Dict, List
import concurrent.futures
import threading

from rme_graph.storage.db import Database
from rme_graph.extraction.languages.base import LanguageExtractor


class ExtractionCoordinator:
    """Coordinates parsing across files, incremental indexing, and database upserts.

    Two-phase approach:
    1. Parallel per-file extraction (AST → nodes/edges, pending_calls stored in metadata)
    2. Serial cross-file call resolution (_resolve_pending_edges) after all files indexed
    """

    def __init__(self, repo_root: Path, db: Database, max_workers: int = 4):
        self.repo_root = repo_root
        self.db = db
        self.max_workers = max_workers
        self.db_lock = threading.Lock()
        self.extractors: Dict[str, LanguageExtractor] = {}
        self._register_extractors()

    def _register_extractors(self):
        try:
            from rme_graph.extraction.languages.python import PythonExtractor
            from rme_graph.extraction.languages.typescript import TypeScriptExtractor
            from rme_graph.extraction.languages.javascript import JavaScriptExtractor
            from rme_graph.extraction.languages.go import GoExtractor
            from rme_graph.extraction.languages.rust import RustExtractor
            from rme_graph.extraction.languages.markdown import MarkdownExtractor
            from rme_graph.extraction.languages.pdf import PDFExtractor

            instances = [
                PythonExtractor(), TypeScriptExtractor(),
                JavaScriptExtractor(), GoExtractor(), RustExtractor(),
                MarkdownExtractor(), PDFExtractor(),
            ]
            for extractor in instances:
                for ext in extractor.extensions:
                    self.extractors[ext] = extractor
        except ImportError:
            pass

        # Dependency manifests (package.json / pyproject.toml / requirements*)
        # are routed by exact FILENAME, not suffix — suffix routing would
        # hijack every .json/.txt in the repo.
        try:
            from rme_graph.extraction.languages.config_deps import ConfigDepsExtractor
            self.manifest_extractor = ConfigDepsExtractor()
        except ImportError:
            self.manifest_extractor = None

        # Optional extractors whose tree-sitter grammars may not be installed.
        # Each is registered independently so a missing grammar never disables
        # the others.
        for module_path, cls_name in (
            ("rme_graph.extraction.languages.java", "JavaExtractor"),
            ("rme_graph.extraction.languages.c_lang", "CExtractor"),
            ("rme_graph.extraction.languages.ruby", "RubyExtractor"),
            ("rme_graph.extraction.languages.csharp", "CSharpExtractor"),
            ("rme_graph.extraction.languages.cpp", "CppExtractor"),
            ("rme_graph.extraction.languages.php", "PhpExtractor"),
            ("rme_graph.extraction.languages.kotlin", "KotlinExtractor"),
        ):
            try:
                module = __import__(module_path, fromlist=[cls_name])
                extractor = getattr(module, cls_name)()
                for ext in extractor.extensions:
                    self.extractors[ext] = extractor
            except Exception:
                continue

    def _extractor_for(self, file_path: Path):
        """Pick the extractor: manifest filenames first, then suffix routing."""
        if self.manifest_extractor is not None and \
                type(self.manifest_extractor).handles(file_path):
            return self.manifest_extractor
        return self.extractors.get(file_path.suffix)

    @staticmethod
    def compute_hash(source: bytes) -> str:
        return hashlib.sha256(source).hexdigest()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def index_file(self, file_path: Path, force: bool = True):
        """Index a single file (used by watch mode). Resolves pending calls after."""
        self._process_file(file_path, force)
        self._resolve_pending_edges()
        self._resolve_pending_refs()

    def remove_file(self, rel_path: str) -> bool:
        """Remove all graph data for a single file path.

        Deletes the file's nodes and every edge touching them, plus its manifest
        row. The `edges` table has no foreign key to `nodes`, so its rows must be
        deleted explicitly (semantic_cache / node_communities / node_stats do
        cascade via ON DELETE CASCADE). Returns True if anything was removed.

        `rel_path` must be the repo-relative POSIX path as stored in `nodes`.
        """
        with self.db_lock:
            cursor = self.db.execute(
                "SELECT id FROM nodes WHERE file_path = ?", (rel_path,)
            )
            node_ids = [r['id'] for r in cursor.fetchall()]

            if node_ids:
                placeholders = ",".join("?" * len(node_ids))
                self.db.execute(
                    f"DELETE FROM edges WHERE source_id IN ({placeholders}) "
                    f"OR target_id IN ({placeholders})",
                    tuple(node_ids) * 2,
                )
                # Cascades to semantic_cache / node_communities / node_stats.
                self.db.execute(
                    "DELETE FROM nodes WHERE file_path = ?", (rel_path,)
                )

            manifest_cur = self.db.execute(
                "DELETE FROM file_manifest WHERE path = ?", (rel_path,)
            )
            self.db.commit()
            return bool(node_ids) or manifest_cur.rowcount > 0

    def prune_deleted_files(self) -> int:
        """Remove graph data for files that no longer exist on disk.

        Walks the file_manifest and drops any entry whose file is gone, keeping
        the graph in sync with the working tree. Returns the number of files
        pruned.
        """
        with self.db_lock:
            cursor = self.db.execute("SELECT path FROM file_manifest")
            manifest_paths = [r['path'] for r in cursor.fetchall()]

        pruned = 0
        for rel_path in manifest_paths:
            if not (self.repo_root / rel_path).exists():
                if self.remove_file(rel_path):
                    pruned += 1
        return pruned

    def index_repository(self, force: bool = False):
        """Scan and index all supported files, then resolve cross-file calls."""
        files_to_process = []
        for root, dirs, files in os.walk(self.repo_root):
            dirs[:] = [d for d in dirs if not d.startswith('.')
                       and d != 'node_modules']
            for file in files:
                p = Path(root) / file
                if self._extractor_for(p) is not None:
                    files_to_process.append(p)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._process_file, f, force): f
                       for f in files_to_process}
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"Error extracting {futures[future]}: {e}")

        # Phase 2: resolve cross-file CALLS stored in node metadata
        self._resolve_pending_edges()
        # Phase 3: link documentation references (`identifier` mentions) to code
        self._resolve_pending_refs()

    # ------------------------------------------------------------------
    # Internal: per-file extraction
    # ------------------------------------------------------------------

    def _process_file(self, file_path: Path, force: bool):
        extractor = self._extractor_for(file_path)
        if not extractor:
            return

        try:
            source = file_path.read_bytes()
        except Exception:
            return

        content_hash = self.compute_hash(source)
        rel_path = str(file_path.relative_to(self.repo_root).as_posix())

        with self.db_lock:
            if not force:
                cursor = self.db.execute(
                    "SELECT content_hash FROM file_manifest WHERE path = ?", (rel_path,)
                )
                row = cursor.fetchone()
                if row and row['content_hash'] == content_hash:
                    return

        nodes, edges = extractor.extract(file_path, source)

        with self.db_lock:
            for node in nodes:
                self.db.upsert_node(
                    node_id=node.id, kind=node.kind, name=node.name,
                    file_path=rel_path, language=node.language,
                    line_start=node.line_start, line_end=node.line_end,
                    content_hash=content_hash, raw_source=node.raw_source,
                    metadata=node.metadata,
                )
            for edge in edges:
                self.db.upsert_edge(
                    source_id=edge.source_id, target_id=edge.target_id,
                    kind=edge.kind, weight=edge.weight, metadata=edge.metadata,
                    confidence=edge.confidence,
                )
            self.db.execute('''
                INSERT INTO file_manifest (path, content_hash, last_indexed, extraction_status)
                VALUES (?, ?, datetime('now'), 'COMPLETED')
                ON CONFLICT(path) DO UPDATE SET
                    content_hash=excluded.content_hash,
                    last_indexed=datetime('now'),
                    extraction_status='COMPLETED'
            ''', (rel_path, content_hash))
            self.db.commit()

    # ------------------------------------------------------------------
    # Internal: cross-file call resolution
    # ------------------------------------------------------------------

    def _resolve_pending_edges(self):
        """Read pending_calls from node metadata and create cross-file CALLS edges.

        Extractors can't resolve cross-file calls at parse time (they only see one
        file at a time). After all files are indexed, this pass looks up call targets
        by name in the DB and creates INFERRED CALLS edges for matched cross-file calls.
        """
        cursor = self.db.execute(
            "SELECT id, language, metadata FROM nodes "
            "WHERE metadata LIKE '%pending_calls%'"
        )
        rows = cursor.fetchall()
        if not rows:
            return

        updated_ids = []

        for row in rows:
            try:
                meta = json.loads(row['metadata'] or '{}')
            except (json.JSONDecodeError, TypeError):
                continue

            pending = meta.get('pending_calls', [])
            if not pending:
                continue

            source_id: str = row['id']
            lang: str = row['language'] or ''

            for call_info in pending:
                name = call_info.get('name', '')
                if not name:
                    continue

                # Look up by name + language, prefer functions/methods/classes
                cur2 = self.db.execute(
                    """SELECT id FROM nodes
                       WHERE name = ? AND language = ?
                         AND kind IN ('function', 'method', 'class')
                       LIMIT 5""",
                    (name, lang),
                )
                matches = [r['id'] for r in cur2.fetchall()]

                for target_id in matches:
                    # Skip self-loops and edges to the same node (those are EXTRACTED already)
                    if target_id == source_id:
                        continue
                    self.db.upsert_edge(
                        source_id=source_id,
                        target_id=target_id,
                        kind='CALLS',
                        weight=1.0,
                        metadata={
                            'call_context': call_info.get('context', 'direct'),
                            'is_awaited': call_info.get('awaited', False),
                            'resolved': 'cross_file',
                        },
                        confidence='INFERRED',
                    )

            # Clear pending_calls so re-runs don't reprocess
            meta.pop('pending_calls', None)
            updated_ids.append((json.dumps(meta) if meta else None, source_id))

        if updated_ids:
            self.db.executemany(
                "UPDATE nodes SET metadata = ? WHERE id = ?", updated_ids
            )
            self.db.commit()

    def _resolve_pending_refs(self):
        """Link doc nodes to the code symbols their backticked text mentions.

        Markdown extraction stores identifier-shaped `mentions` in metadata
        under ``pending_refs`` (it can't see other files at parse time). This
        pass resolves each term against the symbol table and emits INFERRED
        ``references`` edges doc -> code. The no-orphan rule for docs lives
        here: a doc only gains edges for terms that resolve to real nodes.
        ``pending_refs`` is kept in metadata (not popped) so a re-index after
        new code lands can resolve terms that didn't exist yet.
        """
        cursor = self.db.execute(
            "SELECT id, metadata FROM nodes "
            "WHERE kind = 'document' AND metadata LIKE '%pending_refs%'"
        )
        rows = cursor.fetchall()
        if not rows:
            return

        for row in rows:
            try:
                meta = json.loads(row['metadata'] or '{}')
            except (json.JSONDecodeError, TypeError):
                continue
            refs = meta.get('pending_refs', [])
            if not refs:
                continue
            doc_id: str = row['id']
            for term in refs:
                cur2 = self.db.execute(
                    """SELECT id FROM nodes
                       WHERE name = ?
                         AND kind IN ('function', 'method', 'class',
                                      'interface', 'struct', 'type')
                       LIMIT 3""",
                    (term,),
                )
                for r in cur2.fetchall():
                    if r['id'] == doc_id:
                        continue
                    self.db.upsert_edge(
                        source_id=doc_id,
                        target_id=r['id'],
                        kind='references',
                        weight=0.5,
                        metadata={'via': 'doc_backtick'},
                        confidence='INFERRED',
                    )
        self.db.commit()
