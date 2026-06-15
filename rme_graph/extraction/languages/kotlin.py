"""Kotlin extractor — classes, objects, interfaces, functions, calls.

Registered optionally: missing tree_sitter_kotlin never disables others.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tree_sitter import Language, Parser, Node, Query, QueryCursor
import tree_sitter_kotlin as tskotlin

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge
from rme_graph.extraction.languages._common import decode, make_file_node, collect_calls

_LANG = "kotlin"
_BOUNDARY = frozenset({"function_declaration", "class_declaration",
                       "object_declaration", "lambda_literal"})
_SKIP_CALLS = frozenset({
    "println", "print", "listOf", "mapOf", "setOf", "mutableListOf",
    "mutableMapOf", "arrayOf", "let", "also", "apply", "run", "with",
    "toString", "first", "last", "filter", "map", "forEach", "size",
})

_QUERY = """
(class_declaration (type_identifier) @name) @def
(object_declaration (type_identifier) @name) @def
(function_declaration (simple_identifier) @name) @def
"""


def _first_child_of_type(node: Node, type_names) -> Optional[Node]:
    for c in node.children:
        if c.type in type_names:
            return c
    return None


def _callee(call_node: Node) -> Optional[str]:
    # call_expression's first child is the callee expression.
    if not call_node.children:
        return None
    target = call_node.children[0]
    if target.type == "simple_identifier":
        return decode(target)
    if target.type == "navigation_expression":
        # obj.method(...) — take the last navigation suffix identifier.
        last = None
        for c in target.children:
            if c.type == "navigation_suffix":
                ident = _first_child_of_type(c, ("simple_identifier",))
                if ident is not None:
                    last = decode(ident)
        return last
    return None


class KotlinExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return _LANG

    @property
    def extensions(self) -> List[str]:
        return [".kt", ".kts"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tskotlin.language())
        tree = Parser(lang).parse(source)

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []
        file_id, file_node = make_file_node(_LANG, file_path, source)
        nodes.append(file_node)
        rel_path = file_path.as_posix()

        captures = QueryCursor(Query(lang, _QUERY)).captures(tree.root_node)

        local_symbols: Dict[str, str] = {}
        defs = []
        for ts_node in captures.get("def", []):
            if ts_node.type == "function_declaration":
                kind = "function"
                name_node = _first_child_of_type(ts_node, ("simple_identifier",))
            else:
                # `interface Foo` parses as class_declaration with an
                # `interface` keyword child in this grammar.
                kind = "object" if ts_node.type == "object_declaration" else "class"
                if any(c.type == "interface" for c in ts_node.children):
                    kind = "interface"
                name_node = _first_child_of_type(ts_node, ("type_identifier",))
            name = decode(name_node) if name_node else None
            if not name:
                continue
            n_id = f"{_LANG}:{rel_path}:{kind}:{name}"
            local_symbols[name] = n_id
            defs.append((ts_node, kind, n_id, name))

        for ts_node, kind, n_id, name in defs:
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))
            meta: Dict = {}

            # Supertypes: `: Base(), Iface` lives under delegation_specifier(s).
            for child in ts_node.children:
                if "delegation_specifier" in child.type or child.type == "supertype_list":
                    for ident in _walk_type_identifiers(child):
                        base = ident.split("<")[0].split(".")[-1]
                        if not base or base == name:
                            continue
                        conf = "EXTRACTED" if base in local_symbols else "INFERRED"
                        tgt = local_symbols.get(base, f"{_LANG}:class:{base}")
                        edges.append(ExtractedEdge(
                            source_id=n_id, target_id=tgt,
                            kind="INHERITS", confidence=conf))

            if kind == "function":
                body = _first_child_of_type(ts_node, ("function_body",))
                if body is not None:
                    pending = []
                    for callee in collect_calls(body, boundary=_BOUNDARY,
                                                call_type="call_expression",
                                                get_callee=_callee):
                        if callee in _SKIP_CALLS or callee == name:
                            continue
                        if callee in local_symbols:
                            edges.append(ExtractedEdge(
                                source_id=n_id, target_id=local_symbols[callee],
                                kind="CALLS"))
                        else:
                            pending.append({"name": callee, "context": "direct"})
                    if pending:
                        meta["pending_calls"] = pending[:30]

            nodes.append(ExtractedNode(
                node_id=n_id, kind=kind, name=name, file_path=rel_path,
                language=_LANG,
                line_start=ts_node.start_point[0] + 1,
                line_end=ts_node.end_point[0] + 1,
                raw_source=decode(ts_node)[:16000],
                metadata=meta or None,
            ))

        return nodes, edges


def _walk_type_identifiers(node: Node) -> List[str]:
    """Collect type_identifier texts anywhere under `node`."""
    found: List[str] = []

    def walk(n: Node):
        if n.type in ("type_identifier", "user_type", "simple_identifier"):
            text = decode(n)
            if text and text[0].isupper():
                found.append(text)
                return
        for c in n.children:
            walk(c)

    walk(node)
    return found
