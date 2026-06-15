from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tree_sitter import Language, Parser, Node
import tree_sitter_go as tsgo

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge

_SKIP_CALLS = frozenset({
    'make', 'new', 'len', 'cap', 'append', 'copy', 'delete', 'close',
    'panic', 'recover', 'print', 'println', 'real', 'imag', 'complex',
    'string', 'int', 'int8', 'int16', 'int32', 'int64',
    'uint', 'uint8', 'uint16', 'uint32', 'uint64', 'uintptr',
    'float32', 'float64', 'byte', 'rune', 'bool', 'error',
})

_BOUNDARY = frozenset({
    'function_declaration', 'method_declaration', 'func_literal',
    'source_file',
})


def _decode(node: Optional[Node]) -> str:
    return node.text.decode('utf-8', errors='replace') if node else ''


def _call_context(call_node: Node) -> str:
    parent = call_node.parent
    while parent is not None:
        t = parent.type
        if t == 'return_statement':
            return 'return'
        if t in ('if_statement', 'for_statement', 'expression_switch_statement'):
            return 'condition'
        if t == 'go_statement':
            return 'goroutine'
        if t == 'defer_statement':
            return 'defer'
        if t in ('short_var_declaration', 'var_declaration', 'assignment_statement'):
            return 'assignment'
        if t in _BOUNDARY:
            break
        parent = parent.parent
    return 'direct'


def _collect_calls(body: Node) -> List[Tuple[str, str, bool]]:
    results: List[Tuple[str, str, bool]] = []

    def walk(node: Node) -> None:
        if node.type in ('function_declaration', 'method_declaration', 'func_literal'):
            return

        if node.type == 'call_expression':
            func = node.child_by_field_name('function')
            callee: Optional[str] = None
            if func is not None:
                if func.type == 'identifier':
                    callee = _decode(func)
                elif func.type == 'selector_expression':
                    field = func.child_by_field_name('field')
                    if field:
                        callee = _decode(field)

            if callee:
                ctx = _call_context(node)
                results.append((callee, ctx, False))

        for child in node.children:
            walk(child)

    walk(body)
    return results


class GoExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return "go"

    @property
    def extensions(self) -> List[str]:
        return [".go"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tsgo.language())
        parser = Parser(lang)
        tree = parser.parse(source)

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []

        rel_path = file_path.as_posix()
        file_id = f"go:{rel_path}:file"

        nodes.append(ExtractedNode(
            node_id=file_id, kind="file", name=file_path.name,
            file_path=rel_path, language="go",
            line_start=1, line_end=max(1, len(source.splitlines())),
            raw_source=source.decode('utf-8', errors='replace'),
        ))

        query_str = """
        (function_declaration name: (identifier) @name) @def
        (method_declaration name: (field_identifier) @name) @def
        (type_declaration (type_spec name: (type_identifier) @name)) @def
        (import_spec path: (interpreted_string_literal) @import) @import_def
        """
        from tree_sitter import Query, QueryCursor
        query = Query(lang, query_str)
        cursor = QueryCursor(query)
        captures = cursor.captures(tree.root_node)

        # First pass: build local symbol table
        local_symbols: Dict[str, str] = {}
        def_nodes = []

        for capture_name, ts_nodes in captures.items():
            if capture_name != "def":
                continue
            for ts_node in ts_nodes:
                kind = "type" if ts_node.type == "type_declaration" else "function"
                if kind == "type":
                    name_node = next(
                        (c.children[0] for c in ts_node.children
                         if c.type == "type_spec" and c.children),
                        None,
                    )
                else:
                    name_node = next(
                        (c for c in ts_node.children if "identifier" in c.type),
                        None,
                    )
                node_name = _decode(name_node) if name_node else "anonymous"
                n_id = f"go:{rel_path}:{kind}:{node_name}"
                local_symbols[node_name] = n_id
                def_nodes.append((ts_node, kind, n_id, node_name))

        # Second pass: emit nodes + edges
        for ts_node, kind, n_id, node_name in def_nodes:
            node_meta: Dict = {}
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))

            # EMBEDS: struct embedding (Go's form of composition/inheritance)
            if kind == "type":
                def scan_struct_embedding(node: Node) -> None:
                    if node.type == 'field_declaration':
                        # Embedded field: no explicit name, just a type
                        names = [c for c in node.children
                                 if c.type in ('type_identifier', 'pointer_type')]
                        types = [c for c in node.children if c.type == 'field_identifier']
                        # An embedded field has a type but no field name
                        if not types and names:
                            embedded = _decode(names[0]).lstrip('*')
                            conf = 'EXTRACTED' if embedded in local_symbols else 'INFERRED'
                            tgt = local_symbols.get(embedded, f"go:type:{embedded}")
                            edges.append(ExtractedEdge(
                                source_id=n_id, target_id=tgt,
                                kind='EMBEDS', confidence=conf,
                            ))
                    for c in node.children:
                        scan_struct_embedding(c)
                scan_struct_embedding(ts_node)

            # CALLS within function/method bodies
            body = ts_node.child_by_field_name('body')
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
                file_path=rel_path, language="go",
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
                import_target = _decode(ts_node).strip('"')
                target_id = f"go:module:{import_target}"
                edges.append(ExtractedEdge(source_id=file_id, target_id=target_id, kind="IMPORTS"))

        return nodes, edges
