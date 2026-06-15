"""Tests for RustExtractor — functions, structs, enums, traits, impls, and use declarations."""
import pytest
from pathlib import Path
from rme_graph.extraction.languages.rust import RustExtractor

EXTRACTOR = RustExtractor()

RUST_SOURCE = b"""\
use std::collections::HashMap;
use serde::Serialize;

#[derive(Debug)]
pub struct UserStore {
    data: HashMap<u64, String>,
}

pub enum Status {
    Active,
    Inactive,
}

pub trait Repository {
    fn find(&self, id: u64) -> Option<String>;
}

impl UserStore {
    pub fn new() -> Self {
        UserStore { data: HashMap::new() }
    }
}

impl Repository for UserStore {
    fn find(&self, id: u64) -> Option<String> {
        self.data.get(&id).cloned()
    }
}

fn helper(x: u32) -> u32 {
    x * 2
}
"""


def _extract(source: bytes = RUST_SOURCE, filename: str = "lib.rs"):
    path = Path(f"/fake/{filename}")
    return EXTRACTOR.extract(path, source)


def test_extensions():
    assert ".rs" in EXTRACTOR.extensions


def test_language_name():
    assert EXTRACTOR.language == "rust"


def test_file_node_created():
    nodes, _ = _extract()
    assert any(n.kind == "file" for n in nodes)


def test_struct_extracted():
    nodes, _ = _extract()
    struct_names = {n.name for n in nodes if n.kind == "struct"}
    assert "UserStore" in struct_names


def test_enum_extracted():
    nodes, _ = _extract()
    enum_names = {n.name for n in nodes if n.kind == "enum"}
    assert "Status" in enum_names


def test_trait_extracted():
    nodes, _ = _extract()
    trait_names = {n.name for n in nodes if n.kind == "trait"}
    assert "Repository" in trait_names


def test_impl_extracted():
    nodes, _ = _extract()
    # impl blocks produce "impl" kind nodes
    impl_names = {n.name for n in nodes if n.kind == "impl"}
    assert "UserStore" in impl_names


def test_function_extracted():
    nodes, _ = _extract()
    func_names = {n.name for n in nodes if n.kind == "function"}
    assert "helper" in func_names or "new" in func_names or "find" in func_names


def test_use_imports_extracted():
    _, edges = _extract()
    import_targets = {e.target_id for e in edges if e.kind == "IMPORTS"}
    assert any("HashMap" in t or "collections" in t for t in import_targets)


def test_contains_edges_present():
    _, edges = _extract()
    kinds = {e.kind for e in edges}
    assert "CONTAINS" in kinds


def test_node_line_numbers_set():
    nodes, _ = _extract()
    for n in nodes:
        if n.kind in ("function", "struct", "enum", "trait"):
            assert n.line_start > 0
            assert n.line_end >= n.line_start


def test_empty_file_returns_file_node():
    nodes, _ = _extract(b"// empty\n")
    assert len(nodes) >= 1
    assert nodes[0].kind == "file"


def test_all_nodes_have_rust_language():
    nodes, _ = _extract()
    for n in nodes:
        if n.kind != "db_table":
            assert n.language == "rust"
