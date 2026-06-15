import os
import pytest
import sqlite3
import base64
from pathlib import Path
from rme_graph.storage.db import Database

@pytest.fixture
def in_memory_db():
    """Provides a fresh, isolated, in-memory SQLite database for testing."""
    # SQLite allows memory DBs, but cross-thread sharing needs check_same_thread=False
    # For RME, we can just use a temp file database to be safe with multithreading
    db_path = Path(":memory:")
    db = Database(db_path)
    
    # Actually, RME uses threading. To avoid "database is locked" or memory issues across threads,
    # let's just use a real file in a tmpdir
    return db

@pytest.fixture
def tmp_db(tmp_path):
    db_path = tmp_path / "test_memory.db"
    db = Database(db_path)
    db.connect()
    
    # Run migrations
    migrations_dir = Path(__file__).parent.parent / "rme_graph" / "storage" / "migrations"
    db.run_migrations(migrations_dir)
    
    yield db
    db.close()

@pytest.fixture
def mock_repo(tmp_path):
    """Creates a mock repository with various file types for extraction testing."""
    repo = tmp_path / "mock_repo"
    repo.mkdir()

    # 1. Python file with nested functions and DB connections
    py_code = """
import os

class UserManager:
    def __init__(self):
        pass
        
    def authenticate(self, user_id):
        # Explicit ORM read operation
        user = db.query(User).filter(id=user_id)
        # Raw SQL write operation
        cursor.execute("UPDATE audit_log SET status='logged_in'")
        return True
"""
    (repo / "auth.py").write_text(py_code)

    # 2. Markdown file with links
    md_code = """
# Documentation
This describes the system.
See [Authentication Logic](../auth.py) for details.
"""
    (repo / "docs.md").write_text(md_code)

    # 3. Minimal PDF file (valid dummy PDF generated from base64)
    # This is a tiny 1-page PDF that says "Hello World"
    pdf_base64 = "JVBERi0xLjcKCjEgMCBvYmogICUgZW50cnkgcG9pbnQKPDwKICAvVHlwZSAvQ2F0YWxvZwogIC9QYWdlcyAyIDAgUgo+PgplbmRvYmoKCjIgMCBvYmoKPDwKICAvVHlwZSAvUGFnZXMKICAvTWVkaWFCb3ggWyAwIDAgMjAwIDIwMCBdCiAgL0NvdW50IDEKICAvS2lkcyBbIDMgMCBSIF0KPj4KZW5kb2JqCgozIDAgb2JqCjw8CiAgL1R5cGUgL1BhZ2UKICAvUGFyZW50IDIgMCBSCiAgL1Jlc291cmNlcyA8PAogICAgL0ZvbnQgPDwKICAgICAgL0YxIDQgMCBSCgkgID4+CiAgPj4KICAvQ29udGVudHMgNSAwIFIKPj4KZW5kb2JqCgo0IDAgb2JqCjw8CiAgL1R5cGUgL0ZvbnQKICAvU3VidHlwZSAvVHlwZTEKICAvQmFzZUZvbnQgL1RpbWVzLVJvbWFuCj4+CmVuZG9iagoKNSAwIG9iago8PAogIC9MZW5ndGggMjEKPj4Kc3RyZWFtCkJUCjcwIDUwIFRECi9GMSAxMiBUZgooSGVsbG8sIFdvcmxkISkgVGoKRVQKZW5kc3RyZWFtCmVuZG9iagoKeHJlZgowIDYKMDAwMDAwMDAwMCA2NTUzNSBmIAowMDAwMDAwMDEwIDAwMDAwIG4gCjAwMDAwMDAwNjggMDAwMDAgbiAKMDAwMDAwMDE2NyAwMDAwMCBuIAowMDAwMDAwMjg3IDAwMDAwIG4gCjAwMDAwMDAzNzMgMDAwMDAgbiAKdHJhaWxlcgo8PAogIC9TaXplIDYKICAvUm9vdCAxIDAgUgo+PgpzdGFydHhyZWYKNDQxCiUlRU9GCg=="
    (repo / "sample.pdf").write_bytes(base64.b64decode(pdf_base64))

    return repo
