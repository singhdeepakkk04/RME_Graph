from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tree_sitter import Language, Parser, Node
import tree_sitter_javascript as tsjavascript

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge

_SKIP_CALLS = frozenset({
    'console', 'log', 'error', 'warn', 'info',
    'setTimeout', 'setInterval', 'clearTimeout', 'clearInterval',
    'Promise', 'resolve', 'reject', 'then', 'catch', 'finally',
    'Array', 'Object', 'String', 'Number', 'Boolean', 'JSON',
    'Math', 'Date', 'Error', 'Map', 'Set',
    'parseInt', 'parseFloat', 'isNaN', 'isFinite',
    'decodeURIComponent', 'encodeURIComponent',
    'push', 'pop', 'shift', 'unshift', 'splice', 'slice',
    'map', 'filter', 'reduce', 'forEach', 'find', 'findIndex',
    'includes', 'indexOf', 'join', 'split', 'replace',
    'toString', 'valueOf', 'hasOwnProperty', 'assign',
    'keys', 'values', 'entries', 'fetch', 'require',
})

_BOUNDARY = frozenset({
    'function_declaration', 'arrow_function', 'function_expression',
    'method_definition', 'class_declaration', 'program',
})


def _decode(node: Optional[Node]) -> str:
    return node.text.decode('utf-8', errors='replace') if node else ''


def _call_context(call_node: Node) -> str:
    parent = call_node.parent
    while parent is not None:
        t = parent.type
        if t == 'return_statement':
            return 'return'
        if t in ('if_statement', 'while_statement', 'for_statement',
                 'ternary_expression', 'logical_expression'):
            return 'condition'
        if t == 'throw_statement':
            return 'raise'
        if t == 'yield_expression':
            return 'yield'
        if t in ('assignment_expression', 'variable_declarator',
                 'lexical_declaration', 'variable_declaration'):
            return 'assignment'
        if t in _BOUNDARY:
            break
        parent = parent.parent
    return 'direct'


def _collect_calls(body: Node) -> List[Tuple[str, str, bool]]:
    results: List[Tuple[str, str, bool]] = []

    def walk(node: Node) -> None:
        if node.type in ('function_declaration', 'arrow_function',
                          'function_expression', 'class_declaration',
                          'class_expression'):
            return

        if node.type == 'call_expression':
            func = node.child_by_field_name('function')
            callee: Optional[str] = None
            if func is not None:
                if func.type == 'identifier':
                    callee = _decode(func)
                elif func.type == 'member_expression':
                    prop = func.child_by_field_name('property')
                    if prop:
                        callee = _decode(prop)

            if callee:
                ctx = _call_context(node)
                is_awaited = (node.parent is not None
                              and node.parent.type == 'await_expression')
                results.append((callee, ctx, is_awaited))

        for child in node.children:
            walk(child)

    walk(body)
    return results


class JavaScriptExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return "javascript"

    @property
    def extensions(self) -> List[str]:
        return [".js", ".jsx", ".mjs", ".cjs"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tsjavascript.language())
        parser = Parser(lang)
        tree = parser.parse(source)

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []

        rel_path = file_path.as_posix()
        file_id = f"javascript:{rel_path}:file"

        nodes.append(ExtractedNode(
            node_id=file_id, kind="file", name=file_path.name,
            file_path=rel_path, language="javascript",
            line_start=1, line_end=max(1, len(source.splitlines())),
            raw_source=source.decode('utf-8', errors='replace'),
        ))

        query_str = """
        (function_declaration name: (identifier) @name) @def
        (class_declaration name: (identifier) @name) @def
        (variable_declarator name: (identifier) @name value: (arrow_function)) @def
        (import_statement source: (string) @import) @import_def
        (call_expression function: (identifier) @req_name arguments: (arguments (string) @import) (#eq? @req_name "require")) @import_def
        """
        from tree_sitter import Query, QueryCursor
        query = Query(lang, query_str)
        cursor = QueryCursor(query)
        captures = cursor.captures(tree.root_node)

        # First pass: collect definitions + local symbols
        local_symbols: Dict[str, str] = {}
        def_nodes = []

        for capture_name, ts_nodes in captures.items():
            if capture_name != "def":
                continue
            for ts_node in ts_nodes:
                kind = ("class"
                        if "class" in ts_node.type
                        else "function")
                name_node = next(
                    (c for c in ts_node.children if c.type == "identifier"), None
                )
                node_name = _decode(name_node) if name_node else "anonymous"
                n_id = f"javascript:{rel_path}:{kind}:{node_name}"
                local_symbols[node_name] = n_id
                def_nodes.append((ts_node, kind, n_id, node_name))

        # Second pass: emit nodes + edges
        for ts_node, kind, n_id, node_name in def_nodes:
            node_meta: Dict = {}
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))

            # INHERITS from class extends
            if kind == "class":
                def scan_heritage(node: Node) -> None:
                    if node.type == 'class_heritage':
                        for item in node.children:
                            if item.type == 'identifier':
                                base = _decode(item)
                                conf = 'EXTRACTED' if base in local_symbols else 'INFERRED'
                                tgt = local_symbols.get(base, f"javascript:class:{base}")
                                edges.append(ExtractedEdge(
                                    source_id=n_id, target_id=tgt,
                                    kind='INHERITS', confidence=conf,
                                ))
                    for c in node.children:
                        scan_heritage(c)
                scan_heritage(ts_node)

            # CALLS within function bodies
            body = ts_node.child_by_field_name('body')
            if body is None and ts_node.type == 'variable_declarator':
                # Arrow function: body is inside the arrow_function child
                arrow = ts_node.child_by_field_name('value')
                body = arrow.child_by_field_name('body') if arrow else None

            if body:
                call_infos = _collect_calls(body)
                pending = []
                for callee, ctx, awaited in call_infos:
                    if callee in local_symbols:
                        edges.append(ExtractedEdge(
                            source_id=n_id,
                            target_id=local_symbols[callee],
                            kind='CALLS',
                            weight=1.0,
                            metadata={'call_context': ctx, 'is_awaited': awaited},
                            confidence='EXTRACTED',
                        ))
                    elif callee not in _SKIP_CALLS:
                        pending.append({'name': callee, 'context': ctx, 'awaited': awaited})
                if pending:
                    node_meta['pending_calls'] = pending

            nodes.append(ExtractedNode(
                node_id=n_id, kind=kind, name=node_name,
                file_path=rel_path, language="javascript",
                line_start=ts_node.start_point[0] + 1,
                line_end=ts_node.end_point[0] + 1,
                raw_source=ts_node.text.decode('utf8', errors='replace'),
                metadata=node_meta,
            ))

        # IMPORTS edges
        for capture_name, ts_nodes in captures.items():
            if capture_name != "import":
                continue
            for ts_node in ts_nodes:
                import_target = _decode(ts_node).strip("'\"")
                target_id = f"javascript:module:{import_target}"
                edges.append(ExtractedEdge(source_id=file_id, target_id=target_id, kind="IMPORTS"))

        return nodes, edges
