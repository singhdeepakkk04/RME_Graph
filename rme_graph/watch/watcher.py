"""File-system watch mode for incremental graph updates.

Uses watchdog to detect changes, then re-indexes only the modified file
so the graph stays fresh without a full `rme index` run.
"""
import time
import threading
from pathlib import Path
from typing import Set

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler, FileSystemEvent
    _WATCHDOG_AVAILABLE = True
except ImportError:
    _WATCHDOG_AVAILABLE = False

# Extensions that the extraction pipeline can handle
_WATCHED_EXTENSIONS: Set[str] = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs",
    ".java", ".c", ".h", ".rb", ".cs",
}

# Debounce window: coalesce rapid saves into a single re-index
_DEBOUNCE_SECONDS = 1.5


class _ChangeHandler(FileSystemEventHandler if _WATCHDOG_AVAILABLE else object):
    """watchdog event handler that batches changes and triggers re-indexing."""

    def __init__(self, coordinator, db, root: Path, on_event=None):
        if _WATCHDOG_AVAILABLE:
            super().__init__()
        self._coordinator = coordinator
        self._db = db
        self._root = root
        self._on_event = on_event  # optional callback for tests / stdout logging
        self._pending: Set[Path] = set()
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None

    def on_modified(self, event: "FileSystemEvent"):
        self._enqueue(event.src_path)

    def on_created(self, event: "FileSystemEvent"):
        self._enqueue(event.src_path)

    def on_moved(self, event: "FileSystemEvent"):
        # Remove the old path's graph data, then index the new location.
        self._remove(event.src_path)
        self._enqueue(event.dest_path)

    def on_deleted(self, event: "FileSystemEvent"):
        self._remove(event.src_path)

    def _remove(self, path_str: str):
        """Prune graph data for a deleted/moved-away file (best effort)."""
        path = Path(path_str)
        if path.suffix not in _WATCHED_EXTENSIONS:
            return
        try:
            rel = path.relative_to(self._root).as_posix()
        except ValueError:
            return
        try:
            self._coordinator.remove_file(rel)
            self._db.commit()
            msg = f"[rme watch] removed: {rel}"
        except Exception as exc:
            msg = f"[rme watch] error removing {rel}: {exc}"
        if self._on_event:
            self._on_event(msg)
        else:
            print(msg, flush=True)

    def _enqueue(self, path_str: str):
        path = Path(path_str)
        if path.is_dir():
            return
        if path.suffix not in _WATCHED_EXTENSIONS:
            return

        with self._lock:
            self._pending.add(path)
            # Reset debounce timer so rapid saves coalesce
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(_DEBOUNCE_SECONDS, self._flush)
            self._timer.daemon = True
            self._timer.start()

    def _flush(self):
        with self._lock:
            paths = list(self._pending)
            self._pending.clear()
            self._timer = None

        for path in paths:
            try:
                rel = path.relative_to(self._root)
            except ValueError:
                rel = path

            msg = f"[rme watch] changed: {rel}"
            if self._on_event:
                self._on_event(msg)
            else:
                print(msg, flush=True)

            try:
                self._coordinator.index_file(path, force=True)
                self._db.commit()
                ok_msg = f"[rme watch] re-indexed: {rel}"
            except Exception as exc:
                ok_msg = f"[rme watch] error indexing {rel}: {exc}"

            if self._on_event:
                self._on_event(ok_msg)
            else:
                print(ok_msg, flush=True)


class RepoWatcher:
    """Watches a repository directory and incrementally re-indexes changed files.

    Usage::

        watcher = RepoWatcher(root, db, coordinator)
        watcher.start()      # begins watching in background thread
        watcher.join()       # blocks until Ctrl-C / stop()
        watcher.stop()       # graceful shutdown (also called on KeyboardInterrupt)
    """

    def __init__(self, root: Path, db, coordinator, on_event=None):
        if not _WATCHDOG_AVAILABLE:
            raise RuntimeError(
                "watchdog is not installed. Run: pip install watchdog"
            )
        self._root = root
        self._handler = _ChangeHandler(coordinator, db, root, on_event=on_event)
        self._observer = Observer()
        self._observer.schedule(self._handler, str(root), recursive=True)

    def start(self):
        """Start the background observer thread."""
        self._observer.start()

    def stop(self):
        """Signal the observer to stop and wait for it to finish."""
        self._observer.stop()
        self._observer.join()

    def join(self):
        """Block the calling thread until KeyboardInterrupt, then stop cleanly."""
        try:
            while self._observer.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            self.stop()
