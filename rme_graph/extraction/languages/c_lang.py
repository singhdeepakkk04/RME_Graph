"""C extractor — functions, structs/enums/unions, #includes, calls."""
from pathlib import Path
from typing import List, Tuple, Dict, Optional

from tree_sitter import Language, Parser, Node, Query, QueryCursor
import tree_sitter_c as tsc

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge
from rme_graph.extraction.languages._common import decode, make_file_node, collect_calls

_LANG = "c"
_BOUNDARY = frozenset({"function_definition"})
_SKIP_CALLS = frozenset({
    "printf", "fprintf", "sprintf", "snprintf", "scanf", "malloc", "free",
    "calloc", "realloc", "memcpy", "memset", "strlen", "strcmp", "strcpy",
    "sizeof", "assert", "exit", "fopen", "fclose", "fread", "fwrite",
})

_KIND_BY_TYPE = {
    "struct_specifier": "struct",
    "enum_specifier": "enum",
    "union_specifier": "union",
}

_QUERY = """
(function_definition) @func
(struct_specifier name: (type_identifier) @name) @type
(enum_specifier name: (type_identifier) @name) @type
(union_specifier name: (type_identifier) @name) @type
(preproc_include) @include
"""


def _function_name(fd: Node) -> Optional[str]:
    """Find the function name under a function_definition's declarator chain."""
    declarator = fd.child_by_field_name("declarator")
    node = declarator
    # Unwrap pointer_declarator etc. until we reach the function_declarator.
    while node is not None and node.type != "function_declarator":
        inner = node.child_by_field_name("declarator")
        if inner is None:
            break
        node = inner
    if node is not None and node.type == "function_declarator":
        ident = node.child_by_field_name("declarator")
        while ident is not None and ident.type != "identifier":
            ident = ident.child_by_field_name("declarator")
        return decode(ident) if ident else None
    return None


def _callee(call_node: Node) -> Optional[str]:
    func = call_node.child_by_field_name("function")
    if func is None:
        return None
    if func.type == "identifier":
        return decode(func)
    if func.type == "field_expression":
        field = func.child_by_field_name("field")
        return decode(field) if field else None
    return None


class CExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return _LANG

    @property
    def extensions(self) -> List[str]:
        return [".c", ".h"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tsc.language())
        tree = Parser(lang).parse(source)

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []
        file_id, file_node = make_file_node(_LANG, file_path, source)
        nodes.append(file_node)
        rel_path = file_path.as_posix()

        captures = QueryCursor(Query(lang, _QUERY)).captures(tree.root_node)

        # First pass: local symbols (functions + types).
        local_symbols: Dict[str, str] = {}
        defs = []  # (ts_node, kind, n_id, name, body_or_none)
        for fd in captures.get("func", []):
            name = _function_name(fd)
            if not name:
                continue
            n_id = f"{_LANG}:{rel_path}:function:{name}"
            local_symbols[name] = n_id
            defs.append((fd, "function", n_id, name))
        for ts_node in captures.get("type", []):
            kind = _KIND_BY_TYPE.get(ts_node.type, "struct")
            name_node = ts_node.child_by_field_name("name")
            if not name_node:
                continue
            name = decode(name_node)
            n_id = f"{_LANG}:{rel_path}:{kind}:{name}"
            local_symbols[name] = n_id
            defs.append((ts_node, kind, n_id, name))

        # Second pass: emit.
        for ts_node, kind, n_id, name in defs:
            meta: Dict = {}
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))

            if kind == "function":
                body = ts_node.child_by_field_name("body")
                if body:
                    pending = []
                    for callee in collect_calls(body, boundary=_BOUNDARY,
                                                call_type="call_expression", get_callee=_callee):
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

        # #include -> IMPORTS.
        for inc in captures.get("include", []):
            target = decode(inc).replace("#include", "").strip().strip('"<>')
            if target:
                edges.append(ExtractedEdge(source_id=file_id,
                                           target_id=f"{_LANG}:module:{target}", kind="IMPORTS"))

        return nodes, edges
