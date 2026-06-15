"""C++ extractor — classes, structs, functions, methods, inheritance, calls.

Registered optionally by the coordinator: if tree_sitter_cpp is not
installed, the import fails and every other language keeps working.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tree_sitter import Language, Parser, Node, Query, QueryCursor
import tree_sitter_cpp as tscpp

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge
from rme_graph.extraction.languages._common import decode, make_file_node, collect_calls

_LANG = "cpp"
_BOUNDARY = frozenset({"function_definition", "class_specifier",
                       "struct_specifier", "lambda_expression"})
_SKIP_CALLS = frozenset({
    "printf", "sprintf", "fprintf", "malloc", "free", "memcpy", "memset",
    "strlen", "strcmp", "size", "begin", "end", "push_back", "emplace_back",
    "at", "get", "reset", "c_str", "data", "find", "insert", "erase", "clear",
})

_QUERY = """
(function_definition) @def
(class_specifier name: (type_identifier) @name) @def
(struct_specifier name: (type_identifier) @name) @def
(preproc_include) @import
"""


def _function_name(def_node: Node) -> Optional[str]:
    """Descend through declarators (pointers, references) to the identifier."""
    decl = def_node.child_by_field_name("declarator")
    seen = 0
    while decl is not None and seen < 8:
        if decl.type == "function_declarator":
            inner = decl.child_by_field_name("declarator")
            if inner is not None:
                if inner.type in ("identifier", "field_identifier",
                                  "operator_name", "destructor_name"):
                    return decode(inner)
                if inner.type == "qualified_identifier":
                    name = inner.child_by_field_name("name")
                    return decode(name) if name else decode(inner)
            return None
        decl = decl.child_by_field_name("declarator")
        seen += 1
    return None


def _callee(call_node: Node) -> Optional[str]:
    fn = call_node.child_by_field_name("function")
    if fn is None:
        return None
    if fn.type == "identifier":
        return decode(fn)
    if fn.type == "field_expression":
        field = fn.child_by_field_name("field")
        return decode(field) if field else None
    if fn.type == "qualified_identifier":
        name = fn.child_by_field_name("name")
        return decode(name) if name else None
    return None


class CppExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return _LANG

    @property
    def extensions(self) -> List[str]:
        return [".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tscpp.language())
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
            if ts_node.type == "function_definition":
                kind = "function"
                name = _function_name(ts_node)
            else:
                kind = "class" if ts_node.type == "class_specifier" else "struct"
                name_node = ts_node.child_by_field_name("name")
                name = decode(name_node) if name_node else None
            if not name:
                continue
            n_id = f"{_LANG}:{rel_path}:{kind}:{name}"
            local_symbols[name] = n_id
            defs.append((ts_node, kind, n_id, name))

        for ts_node, kind, n_id, name in defs:
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))
            meta: Dict = {}

            # INHERITS — base_class_clause lists the parents.
            if kind in ("class", "struct"):
                for child in ts_node.children:
                    if child.type == "base_class_clause":
                        for c in child.children:
                            if c.type in ("type_identifier", "qualified_identifier"):
                                base = decode(c).split("::")[-1]
                                conf = "EXTRACTED" if base in local_symbols else "INFERRED"
                                tgt = local_symbols.get(base, f"{_LANG}:class:{base}")
                                edges.append(ExtractedEdge(
                                    source_id=n_id, target_id=tgt,
                                    kind="INHERITS", confidence=conf))

            # Calls — local ones become edges, the rest go to pending_calls.
            if kind == "function":
                body = ts_node.child_by_field_name("body")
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

        # IMPORTS — #include directives.
        for inc in captures.get("import", []):
            path_node = inc.child_by_field_name("path")
            target = decode(path_node).strip('"<>') if path_node else ""
            if target:
                edges.append(ExtractedEdge(
                    source_id=file_id, target_id=f"{_LANG}:include:{target}",
                    kind="IMPORTS", confidence="INFERRED"))

        return nodes, edges
