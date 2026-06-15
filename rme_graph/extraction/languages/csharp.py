"""C# extractor — classes, interfaces, structs, enums, methods, bases, calls."""
from pathlib import Path
from typing import List, Tuple, Dict, Optional

from tree_sitter import Language, Parser, Node, Query, QueryCursor
import tree_sitter_c_sharp as tscs

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge
from rme_graph.extraction.languages._common import decode, make_file_node, collect_calls

_LANG = "csharp"
_BOUNDARY = frozenset({"method_declaration", "constructor_declaration",
                       "class_declaration", "lambda_expression", "local_function_statement"})
_SKIP_CALLS = frozenset({
    "WriteLine", "Write", "ToString", "Equals", "GetHashCode", "Format",
    "Add", "Remove", "Contains", "Count", "Parse", "TryParse", "nameof",
})

_KIND_BY_TYPE = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "struct_declaration": "struct",
    "enum_declaration": "enum",
    "method_declaration": "method",
    "constructor_declaration": "method",
}

_QUERY = """
(class_declaration name: (identifier) @name) @def
(interface_declaration name: (identifier) @name) @def
(struct_declaration name: (identifier) @name) @def
(enum_declaration name: (identifier) @name) @def
(method_declaration name: (identifier) @name) @def
(constructor_declaration name: (identifier) @name) @def
(using_directive) @using
"""


def _callee(call_node: Node) -> Optional[str]:
    func = call_node.child_by_field_name("function")
    if func is None:
        return None
    if func.type == "identifier":
        return decode(func)
    if func.type == "member_access_expression":
        name = func.child_by_field_name("name")
        return decode(name) if name else None
    return None


class CSharpExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return _LANG

    @property
    def extensions(self) -> List[str]:
        return [".cs"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tscs.language())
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
            kind = _KIND_BY_TYPE.get(ts_node.type, "method")
            name_node = ts_node.child_by_field_name("name")
            name = decode(name_node) if name_node else "anonymous"
            n_id = f"{_LANG}:{rel_path}:{kind}:{name}"
            local_symbols[name] = n_id
            defs.append((ts_node, kind, n_id, name))

        for ts_node, kind, n_id, name in defs:
            meta: Dict = {}
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))

            # Base list (classes/interfaces). C# can't distinguish base class vs
            # interface syntactically, so emit INHERITS with INFERRED confidence.
            base_list = next((c for c in ts_node.children if c.type == "base_list"), None)
            if base_list:
                for c in base_list.children:
                    if c.type in ("identifier", "generic_name", "qualified_name"):
                        base = decode(c.child_by_field_name("name") or c)
                        base = base.split("<")[0].split(".")[-1]
                        conf = "EXTRACTED" if base in local_symbols else "INFERRED"
                        tgt = local_symbols.get(base, f"{_LANG}:class:{base}")
                        edges.append(ExtractedEdge(source_id=n_id, target_id=tgt,
                                                   kind="INHERITS", confidence=conf))

            body = ts_node.child_by_field_name("body")
            if body:
                pending = []
                for callee in collect_calls(body, boundary=_BOUNDARY,
                                            call_type="invocation_expression", get_callee=_callee):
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

        # using -> IMPORTS.
        for u in captures.get("using", []):
            target = decode(u).replace("using", "").replace("static", "").strip().rstrip(";")
            if target:
                edges.append(ExtractedEdge(source_id=file_id,
                                           target_id=f"{_LANG}:module:{target}", kind="IMPORTS"))

        return nodes, edges
