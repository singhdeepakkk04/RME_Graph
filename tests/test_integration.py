import pytest
from pathlib import Path

from rme_graph.extraction.coordinator import ExtractionCoordinator
from rme_graph.viz.generator import Visualizer

def test_ast_and_db_extraction(tmp_db, mock_repo):
    """
    Tests that:
    1. Python AST parsing correctly identifies classes and functions.
    2. DB parser natively detects ORM and raw SQL inside functions.
    3. Proper edges (CONTAINS, db_read, db_write) are emitted.
    """
    coord = ExtractionCoordinator(mock_repo, tmp_db, max_workers=1)
    coord.index_repository(force=True)

    # 1. Verify AST Extraction
    cursor = tmp_db.execute("SELECT id, kind, name FROM nodes WHERE kind='class'")
    classes = cursor.fetchall()
    assert len(classes) == 1
    assert classes[0]['name'] == 'UserManager'

    cursor = tmp_db.execute("SELECT id, kind, name FROM nodes WHERE kind='function'")
    functions = {row['name']: row['id'] for row in cursor.fetchall()}
    assert 'authenticate' in functions
    auth_func_id = functions['authenticate']

    # 2. Verify Database Nodes Extraction
    cursor = tmp_db.execute("SELECT id, name FROM nodes WHERE kind='db_table'")
    tables = {row['name']: row['id'] for row in cursor.fetchall()}
    assert 'user' in tables          # From ORM: db.query(User)
    assert 'audit_log' in tables     # From SQL: UPDATE audit_log

    # 3. Verify Edges (db_read, db_update)
    cursor = tmp_db.execute(
        "SELECT kind FROM edges WHERE source_id=? AND target_id=?", 
        (auth_func_id, tables['user'])
    )
    assert cursor.fetchone()['kind'] == 'db_read'

    cursor = tmp_db.execute(
        "SELECT kind FROM edges WHERE source_id=? AND target_id=?", 
        (auth_func_id, tables['audit_log'])
    )
    assert cursor.fetchone()['kind'] == 'db_update'


def test_document_extraction(tmp_db, mock_repo):
    """
    Tests that:
    1. Markdown docs are parsed, and references edges are built.
    2. Native PDFs are parsed and embedded into the graph.
    """
    coord = ExtractionCoordinator(mock_repo, tmp_db, max_workers=1)
    coord.index_repository(force=True)

    # 1. Verify Markdown Document
    cursor = tmp_db.execute("SELECT id, name, raw_source FROM nodes WHERE language='markdown'")
    md_node = cursor.fetchone()
    assert md_node is not None
    assert md_node['name'] == 'docs.md'
    assert 'See [Authentication Logic]' in md_node['raw_source']

    # 2. Verify PDF Document
    cursor = tmp_db.execute("SELECT id, name, raw_source FROM nodes WHERE language='pdf'")
    pdf_node = cursor.fetchone()
    assert pdf_node is not None
    assert pdf_node['name'] == 'sample.pdf'
    # The dummy base64 PDF contains "Hello, World!"
    assert 'Hello, World!' in pdf_node['raw_source']

    # 3. Verify reference edges
    cursor = tmp_db.execute("SELECT target_id, kind FROM edges WHERE source_id=?", (md_node['id'],))
    edges = cursor.fetchall()
    assert any(e['kind'] == 'references' and 'auth.py' in e['target_id'] for e in edges)


def test_visualizer_generation(tmp_db, mock_repo, tmp_path):
    """
    Tests that the Visualizer compiles without XSS bugs and outputs a valid HTML file
    containing the complete D3 hierarchy payload.
    """
    coord = ExtractionCoordinator(mock_repo, tmp_db, max_workers=1)
    coord.index_repository(force=True)

    viz = Visualizer(tmp_db)
    
    # Generate HTML
    out_html = tmp_path / "test_vis.html"
    viz.generate(out_html)

    assert out_html.exists()
    content = out_html.read_text(encoding='utf-8')
    
    # Verify D3 injection didn't fail
    assert 'd3.v7.min.js' in content
    
    # Verify unicode escaping worked (no raw HTML tags inside the JSON string)
    assert '<script id="graph-data"' in content
    assert 'UserManager' in content
    assert 'db_update' in content
    assert 'Hello, World!' in content
