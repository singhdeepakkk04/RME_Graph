"""Java extractor — classes, interfaces, enums, methods, inheritance, calls."""
from pathlib import Path
from typing import List, Tuple, Dict, Optional

from tree_sitter import Language, Parser, Node, Query, QueryCursor
import tree_sitter_java as tsjava

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge
from rme_graph.extraction.languages._common import decode, make_file_node, collect_calls

_LANG = "java"
_BOUNDARY = frozenset({"method_declaration", "constructor_declaration",
                       "class_declaration", "lambda_expression"})
_SKIP_CALLS = frozenset({
    "println", "print", "printf", "format", "toString", "equals", "hashCode",
    "valueOf", "length", "size", "get", "put", "add", "remove", "contains",
})

_KIND_BY_TYPE = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "method_declaration": "method",
    "constructor_declaration": "method",
}

_QUERY = """
(class_declaration name: (identifier) @name) @def
(interface_declaration name: (identifier) @name) @def
(enum_declaration name: (identifier) @name) @def
(method_declaration name: (identifier) @name) @def
(constructor_declaration name: (identifier) @name) @def
(import_declaration) @import
"""


def _callee(call_node: Node) -> Optional[str]:
    name = call_node.child_by_field_name("name")
    return decode(name) if name else None


class JavaExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return _LANG

    @property
    def extensions(self) -> List[str]:
        return [".java"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tsjava.language())
        tree = Parser(lang).parse(source)

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []
        file_id, file_node = make_file_node(_LANG, file_path, source)
        nodes.append(file_node)
        rel_path = file_path.as_posix()

        captures = QueryCursor(Query(lang, _QUERY)).captures(tree.root_node)

        # First pass: local symbol table.
        local_symbols: Dict[str, str] = {}
        defs = []
        for ts_node in captures.get("def", []):
            kind = _KIND_BY_TYPE.get(ts_node.type, "method")
            name_node = ts_node.child_by_field_name("name")
            name = decode(name_node) if name_node else "anonymous"
            n_id = f"{_LANG}:{rel_path}:{kind}:{name}"
            local_symbols[name] = n_id
            defs.append((ts_node, kind, n_id, name))

        # Second pass: nodes + edges.
        for ts_node, kind, n_id, name in defs:
            meta: Dict = {}
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))

            # INHERITS (extends) — classes and interfaces.
            superclass = ts_node.child_by_field_name("superclass")
            if superclass:
                for c in superclass.children:
                    if c.type == "type_identifier":
                        base = decode(c)
                        conf = "EXTRACTED" if base in local_symbols else "INFERRED"
                        tgt = local_symbols.get(base, f"{_LANG}:class:{base}")
                        edges.append(ExtractedEdge(source_id=n_id, target_id=tgt,
                                                   kind="INHERITS", confidence=conf))

            # IMPLEMENTS (interfaces) — gather every type in the type_list.
            interfaces = ts_node.child_by_field_name("interfaces")
            if interfaces:
                def scan_ifaces(node: Node):
                    if node.type == "type_identifier":
                        iface = decode(node)
                        conf = "EXTRACTED" if iface in local_symbols else "INFERRED"
                        tgt = local_symbols.get(iface, f"{_LANG}:interface:{iface}")
                        edges.append(ExtractedEdge(source_id=n_id, target_id=tgt,
                                                   kind="IMPLEMENTS", confidence=conf))
                    for c in node.children:
                        scan_ifaces(c)
                scan_ifaces(interfaces)

            # CALLS within the body.
            body = ts_node.child_by_field_name("body")
            if body:
                pending = []
                for callee in collect_calls(body, boundary=_BOUNDARY,
                                            call_type="method_invocation", get_callee=_callee):
                    if callee in local_symbols and local_symbols[callee] != n_id:
                        edges.append(ExtractedEdge(source_id=n_id, target_id=local_symbols[callee],
                                                   kind="CALLS", confidence="EXTRACTED"))
                    elif callee not in _SKIP_CALLS and callee not in local_symbols:
                        pending.append({"name": callee, "context": "direct", "awaited": False})
                if pending:
                    meta["pending_calls"] = pending

            nodes.append(ExtractedNode(
                node_id=n_id, kind=kind, name=name,
                file_path=rel_path, language=_LANG,
                line_start=ts_node.start_point[0] + 1,
                line_end=ts_node.end_point[0] + 1,
                raw_source=decode(ts_node), metadata=meta,
            ))

        # IMPORTS.
        for ts_node in captures.get("import", []):
            target = decode(ts_node).replace("import", "").replace("static", "").strip().rstrip(";")
            edges.append(ExtractedEdge(source_id=file_id,
                                       target_id=f"{_LANG}:module:{target}", kind="IMPORTS"))

        return nodes, edges
