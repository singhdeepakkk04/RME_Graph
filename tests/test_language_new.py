"""Tests for the Java / C / Ruby / C# extractors."""
from pathlib import Path

from rme_graph.extraction.languages.java import JavaExtractor
from rme_graph.extraction.languages.c_lang import CExtractor
from rme_graph.extraction.languages.ruby import RubyExtractor
from rme_graph.extraction.languages.csharp import CSharpExtractor


def _names(nodes, kind=None):
    return {n.name for n in nodes if kind is None or n.kind == kind}


def _edge_kinds(edges):
    return {e.kind for e in edges}


# ── Java ──────────────────────────────────────────────────────────────────────

JAVA = b"""\
package com.example;
import java.util.List;

class Service extends Base implements Runnable {
    void run() { helper(); }
    int helper() { return 1; }
}
interface Runnable {}
"""

def test_java_classes_methods_and_edges():
    nodes, edges = JavaExtractor().extract(Path("/x/Service.java"), JAVA)
    assert "file" in {n.kind for n in nodes}
    assert "Service" in _names(nodes, "class")
    assert "Runnable" in _names(nodes, "interface")
    assert {"run", "helper"} <= _names(nodes, "method")
    kinds = _edge_kinds(edges)
    assert {"CONTAINS", "IMPORTS", "INHERITS", "IMPLEMENTS", "CALLS"} <= kinds
    assert any("java.util.List" in e.target_id for e in edges if e.kind == "IMPORTS")
    # run() calls helper() in the same file -> EXTRACTED CALLS edge.
    assert any(e.kind == "CALLS" and e.target_id.endswith(":method:helper") for e in edges)


def test_java_all_nodes_language():
    nodes, _ = JavaExtractor().extract(Path("/x/Service.java"), JAVA)
    assert all(n.language == "java" for n in nodes if n.kind != "db_table")


# ── C ─────────────────────────────────────────────────────────────────────────

C = b"""\
#include "util.h"
struct Point { int x; int y; };
int helper(int a) { return a; }
int compute(int a) { return helper(a); }
"""

def test_c_functions_structs_includes():
    nodes, edges = CExtractor().extract(Path("/x/main.c"), C)
    assert {"helper", "compute"} <= _names(nodes, "function")
    assert "Point" in _names(nodes, "struct")
    assert any("util.h" in e.target_id for e in edges if e.kind == "IMPORTS")
    # compute calls helper in-file.
    assert any(e.kind == "CALLS" and e.target_id.endswith(":function:helper") for e in edges)


# ── Ruby ──────────────────────────────────────────────────────────────────────

RUBY = b"""\
require "set"

class Animal
end

class Dog < Animal
  def speak
    bark
  end

  def bark
    "woof"
  end
end
"""

def test_ruby_classes_methods_inherits():
    nodes, edges = RubyExtractor().extract(Path("/x/animal.rb"), RUBY)
    assert {"Animal", "Dog"} <= _names(nodes, "class")
    assert {"speak", "bark"} <= _names(nodes, "method")
    assert any(e.kind == "INHERITS" for e in edges)
    assert any("set" in e.target_id for e in edges if e.kind == "IMPORTS")
    # speak calls bark in-file.
    assert any(e.kind == "CALLS" and e.target_id.endswith(":method:bark") for e in edges)


# ── C# ────────────────────────────────────────────────────────────────────────

CSHARP = b"""\
using System;

namespace App {
    class Service : Base {
        void Run() { Helper(); }
        int Helper() { return 1; }
    }
}
"""

def test_csharp_classes_methods_calls():
    nodes, edges = CSharpExtractor().extract(Path("/x/Service.cs"), CSHARP)
    assert "Service" in _names(nodes, "class")
    assert {"Run", "Helper"} <= _names(nodes, "method")
    assert {"CONTAINS", "IMPORTS", "CALLS"} <= _edge_kinds(edges)
    assert any("System" in e.target_id for e in edges if e.kind == "IMPORTS")
    assert any(e.kind == "CALLS" and e.target_id.endswith(":method:Helper") for e in edges)
    assert any(e.kind == "INHERITS" for e in edges)


# ── Empty files degrade to a single file node ─────────────────────────────────

def test_empty_files_return_file_node():
    for ext_cls, name in [(JavaExtractor, "E.java"), (CExtractor, "e.c"),
                          (RubyExtractor, "e.rb"), (CSharpExtractor, "E.cs")]:
        nodes, _ = ext_cls().extract(Path(f"/x/{name}"), b"")
        assert nodes and nodes[0].kind == "file"
