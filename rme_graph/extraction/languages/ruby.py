"""Ruby extractor — modules, classes, methods, inheritance, requires, calls."""
from pathlib import Path
from typing import List, Tuple, Dict, Optional

from tree_sitter import Language, Parser, Node, Query, QueryCursor
import tree_sitter_ruby as tsruby

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge
from rme_graph.extraction.languages._common import decode, make_file_node

_LANG = "ruby"
_BOUNDARY = frozenset({"method", "singleton_method", "class", "module", "do_block", "block"})
_SKIP_CALLS = frozenset({
    "puts", "print", "p", "require", "require_relative", "attr_accessor",
    "attr_reader", "attr_writer", "new", "raise", "include", "extend",
    "freeze", "to_s", "to_i", "to_a", "each", "map", "select", "push",
})

_KIND_BY_TYPE = {
    "module": "module", "class": "class",
    "method": "method", "singleton_method": "method",
}

_QUERY = """
(module name: (constant) @name) @def
(class name: (constant) @name) @def
(method name: (identifier) @name) @def
(singleton_method name: (identifier) @name) @def
"""


def _callee(call_node: Node) -> Optional[str]:
    method = call_node.child_by_field_name("method")
    return decode(method) if method else None


class RubyExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return _LANG

    @property
    def extensions(self) -> List[str]:
        return [".rb"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tsruby.language())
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

            # INHERITS — class Foo < Bar.
            if kind == "class":
                sc = ts_node.child_by_field_name("superclass")
                if sc:
                    base_node = next((c for c in sc.children if c.type == "constant"), None)
                    if base_node:
                        base = decode(base_node)
                        conf = "EXTRACTED" if base in local_symbols else "INFERRED"
                        tgt = local_symbols.get(base, f"{_LANG}:class:{base}")
                        edges.append(ExtractedEdge(source_id=n_id, target_id=tgt,
                                                   kind="INHERITS", confidence=conf))

            # CALLS in method bodies. Ruby is tricky: a bare `foo` call with no
            # parentheses/receiver parses as a plain `identifier`, while `foo(...)`
            # or `obj.foo` parses as a `call`. We collect both, but only treat a
            # bare identifier as a call when it matches a known in-file method
            # (otherwise it could be a local variable -> too noisy for pending).
            if kind == "method":
                body = ts_node.child_by_field_name("body")
                if body:
                    pending = []
                    seen_local = set()

                    def walk(node: Node):
                        if node.type in _BOUNDARY and node is not body:
                            return
                        if node.type == "call":
                            callee = _callee(node)
                            if callee:
                                if callee in local_symbols and local_symbols[callee] != n_id:
                                    seen_local.add(callee)
                                elif callee not in _SKIP_CALLS and callee not in local_symbols:
                                    pending.append({"name": callee, "context": "direct",
                                                    "awaited": False})
                        elif node.type == "identifier":
                            text = decode(node)
                            if text in local_symbols and local_symbols[text] != n_id:
                                seen_local.add(text)
                        for c in node.children:
                            walk(c)

                    for c in body.children:
                        walk(c)

                    for callee in seen_local:
                        edges.append(ExtractedEdge(source_id=n_id, target_id=local_symbols[callee],
                                                   kind="CALLS", confidence="EXTRACTED"))
                    if pending:
                        meta["pending_calls"] = pending

            nodes.append(ExtractedNode(
                node_id=n_id, kind=kind, name=name,
                file_path=rel_path, language=_LANG,
                line_start=ts_node.start_point[0] + 1,
                line_end=ts_node.end_point[0] + 1,
                raw_source=decode(ts_node), metadata=meta,
            ))

        # require / require_relative -> IMPORTS (scan top-level call nodes).
        def scan_requires(node: Node):
            if node.type == "call":
                method = node.child_by_field_name("method")
                if method and decode(method) in ("require", "require_relative"):
                    args = node.child_by_field_name("arguments")
                    if args:
                        for a in args.children:
                            text = decode(a).strip("\"'")
                            if text:
                                edges.append(ExtractedEdge(
                                    source_id=file_id,
                                    target_id=f"{_LANG}:module:{text}", kind="IMPORTS"))
            for c in node.children:
                scan_requires(c)
        scan_requires(tree.root_node)

        return nodes, edges
