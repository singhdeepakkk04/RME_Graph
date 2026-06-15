"""PHP extractor — classes, interfaces, traits, functions, methods, calls.

Registered optionally: missing tree_sitter_php never disables other languages.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tree_sitter import Language, Parser, Node, Query, QueryCursor
import tree_sitter_php as tsphp

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge
from rme_graph.extraction.languages._common import decode, make_file_node, collect_calls

_LANG = "php"
_BOUNDARY = frozenset({"function_definition", "method_declaration",
                       "class_declaration", "anonymous_function_creation_expression",
                       "arrow_function"})
_SKIP_CALLS = frozenset({
    "echo", "print", "isset", "empty", "count", "strlen", "implode", "explode",
    "array_map", "array_filter", "in_array", "array_keys", "array_values",
    "sprintf", "var_dump", "json_encode", "json_decode", "trim", "strtolower",
})

_KIND_BY_TYPE = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "trait_declaration": "trait",
    "function_definition": "function",
    "method_declaration": "method",
}

_QUERY = """
(class_declaration name: (name) @name) @def
(interface_declaration name: (name) @name) @def
(trait_declaration name: (name) @name) @def
(function_definition name: (name) @name) @def
(method_declaration name: (name) @name) @def
"""


def _callee(call_node: Node) -> Optional[str]:
    fn = call_node.child_by_field_name("function")
    if fn is None:
        # member/scoped calls keep the method name in a `name` field.
        name = call_node.child_by_field_name("name")
        return decode(name) if name else None
    if fn.type in ("name", "qualified_name"):
        return decode(fn).split("\\")[-1]
    return None


class PhpExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return _LANG

    @property
    def extensions(self) -> List[str]:
        return [".php"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tsphp.language_php())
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
            kind = _KIND_BY_TYPE.get(ts_node.type, "function")
            name_node = ts_node.child_by_field_name("name")
            name = decode(name_node) if name_node else "anonymous"
            n_id = f"{_LANG}:{rel_path}:{kind}:{name}"
            local_symbols[name] = n_id
            defs.append((ts_node, kind, n_id, name))

        for ts_node, kind, n_id, name in defs:
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))
            meta: Dict = {}

            # INHERITS (extends) / IMPLEMENTS — base_clause and
            # class_interface_clause hold the parent names.
            for child in ts_node.children:
                if child.type in ("base_clause", "class_interface_clause"):
                    edge_kind = "INHERITS" if child.type == "base_clause" else "IMPLEMENTS"
                    for c in child.children:
                        if c.type in ("name", "qualified_name"):
                            base = decode(c).split("\\")[-1]
                            conf = "EXTRACTED" if base in local_symbols else "INFERRED"
                            tgt = local_symbols.get(base, f"{_LANG}:class:{base}")
                            edges.append(ExtractedEdge(
                                source_id=n_id, target_id=tgt,
                                kind=edge_kind, confidence=conf))

            # Calls inside function/method bodies.
            if kind in ("function", "method"):
                body = ts_node.child_by_field_name("body")
                if body is not None:
                    pending = []
                    for call_type in ("function_call_expression",
                                      "member_call_expression",
                                      "scoped_call_expression"):
                        for callee in collect_calls(body, boundary=_BOUNDARY,
                                                    call_type=call_type,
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
