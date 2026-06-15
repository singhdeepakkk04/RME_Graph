"""Tests for GoExtractor — functions, methods, types, and imports."""
import pytest
from pathlib import Path
from rme_graph.extraction.languages.go import GoExtractor

EXTRACTOR = GoExtractor()

GO_SOURCE = b"""\
package main

import (
    "fmt"
    "net/http"
)

type Server struct {
    port int
}

func NewServer(port int) *Server {
    return &Server{port: port}
}

func (s *Server) Start() error {
    fmt.Println("starting")
    return nil
}

func helperFunc() string {
    return "helper"
}
"""


def _extract(source: bytes = GO_SOURCE, filename: str = "main.go"):
    path = Path(f"/fake/{filename}")
    return EXTRACTOR.extract(path, source)


def test_extensions():
    assert ".go" in EXTRACTOR.extensions


def test_language_name():
    assert EXTRACTOR.language == "go"


def test_file_node_created():
    nodes, _ = _extract()
    kinds = {n.kind for n in nodes}
    assert "file" in kinds


def test_functions_extracted():
    nodes, _ = _extract()
    func_names = {n.name for n in nodes if n.kind == "function"}
    assert "NewServer" in func_names
    assert "helperFunc" in func_names


def test_method_extracted():
    nodes, _ = _extract()
    func_names = {n.name for n in nodes if n.kind == "function"}
    assert "Start" in func_names


def test_type_extracted():
    nodes, _ = _extract()
    type_names = {n.name for n in nodes if n.kind == "type"}
    assert "Server" in type_names


def test_imports_extracted():
    _, edges = _extract()
    import_targets = {e.target_id for e in edges if e.kind == "IMPORTS"}
    assert any("fmt" in t for t in import_targets)
    assert any("net/http" in t for t in import_targets)


def test_contains_edges_present():
    _, edges = _extract()
    kinds = {e.kind for e in edges}
    assert "CONTAINS" in kinds


def test_node_line_numbers_set():
    nodes, _ = _extract()
    for n in nodes:
        if n.kind == "function":
            assert n.line_start > 0
            assert n.line_end >= n.line_start


def test_empty_file_returns_file_node():
    nodes, edges = _extract(b"package main\n")
    assert len(nodes) >= 1
    assert nodes[0].kind == "file"


def test_all_nodes_have_go_language():
    nodes, _ = _extract()
    for n in nodes:
        if n.kind != "db_table":
            assert n.language == "go"
