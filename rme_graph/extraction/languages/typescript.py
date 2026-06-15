from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tree_sitter import Language, Parser, Node
import tree_sitter_typescript as tstypescript

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge

_SKIP_CALLS = frozenset({
    'console', 'log', 'error', 'warn', 'info', 'debug',
    'setTimeout', 'setInterval', 'clearTimeout', 'clearInterval',
    'Promise', 'resolve', 'reject', 'then', 'catch', 'finally',
    'Array', 'Object', 'String', 'Number', 'Boolean', 'JSON',
    'Math', 'Date', 'Error', 'Map', 'Set', 'WeakMap', 'WeakSet',
    'parseInt', 'parseFloat', 'isNaN', 'isFinite',
    'decodeURIComponent', 'encodeURIComponent',
    'push', 'pop', 'shift', 'unshift', 'splice', 'slice',
    'map', 'filter', 'reduce', 'forEach', 'find', 'findIndex',
    'includes', 'indexOf', 'join', 'split', 'replace',
    'toString', 'valueOf', 'hasOwnProperty', 'assign',
    'keys', 'values', 'entries', 'fromEntries',
    'fetch', 'require', 'import',
})

_SKIP_TYPES = frozenset({
    'string', 'number', 'boolean', 'void', 'null', 'undefined',
    'any', 'unknown', 'never', 'object', 'symbol', 'bigint',
    'Array', 'Promise', 'Record', 'Partial', 'Required', 'Readonly',
    'Pick', 'Omit', 'Exclude', 'Extract', 'NonNullable', 'ReturnType',
    'InstanceType', 'Parameters', 'ConstructorParameters',
    'T', 'K', 'V', 'U', 'E', 'R',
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
        if t == 'with_statement':
            return 'with'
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
        # Don't recurse into nested function/class definitions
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


def _first_identifier(node: Optional[Node]) -> Optional[str]:
    if node is None:
        return None
    if node.type in ('identifier', 'type_identifier'):
        return _decode(node)
    for child in node.children:
        found = _first_identifier(child)
        if found:
            return found
    return None


class TypeScriptExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return "typescript"

    @property
    def extensions(self) -> List[str]:
        return [".ts", ".tsx"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tstypescript.language_typescript())
        parser = Parser(lang)
        tree = parser.parse(source)

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []

        rel_path = file_path.as_posix()
        file_id = f"typescript:{rel_path}:file"

        nodes.append(ExtractedNode(
            node_id=file_id, kind="file", name=file_path.name,
            file_path=rel_path, language="typescript",
            line_start=1, line_end=max(1, len(source.splitlines())),
            raw_source=source.decode('utf-8', errors='replace'),
        ))

        query_str = """
        (function_declaration name: (identifier) @name) @def
        (class_declaration name: (type_identifier) @name) @def
        (interface_declaration name: (type_identifier) @name) @def
        (method_definition name: (property_identifier) @name) @def
        (import_statement source: (string) @import) @import_def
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
                if "class" in ts_node.type:
                    kind = "class"
                elif "interface" in ts_node.type:
                    kind = "interface"
                else:
                    kind = "function"
                name_node = next(
                    (c for c in ts_node.children
                     if c.type in ("identifier", "type_identifier", "property_identifier")),
                    None,
                )
                node_name = _decode(name_node) if name_node else "anonymous"
                n_id = f"typescript:{rel_path}:{kind}:{node_name}"
                local_symbols[node_name] = n_id
                def_nodes.append((ts_node, kind, n_id, node_name))

        # Second pass: emit nodes + edges
        for ts_node, kind, n_id, node_name in def_nodes:
            node_meta: Dict = {}
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))

            # INHERITS / IMPLEMENTS from class heritage
            if kind in ("class", "interface"):
                heritage = ts_node.child_by_field_name('heritage') or ts_node
                for child in (ts_node.children if kind == 'class' else [ts_node]):
                    # Walk looking for extends_clause / implements_clause
                    def scan_heritage(node: Node) -> None:
                        if node.type == 'extends_clause':
                            for item in node.children:
                                if item.type in ('identifier', 'type_identifier'):
                                    base = _decode(item)
                                    conf = 'EXTRACTED' if base in local_symbols else 'INFERRED'
                                    tgt = local_symbols.get(base, f"typescript:class:{base}")
                                    edges.append(ExtractedEdge(
                                        source_id=n_id, target_id=tgt,
                                        kind='INHERITS', confidence=conf,
                                    ))
                        elif node.type == 'implements_clause':
                            for item in node.children:
                                if item.type in ('identifier', 'type_identifier'):
                                    iface = _decode(item)
                                    conf = 'EXTRACTED' if iface in local_symbols else 'INFERRED'
                                    tgt = local_symbols.get(iface, f"typescript:interface:{iface}")
                                    edges.append(ExtractedEdge(
                                        source_id=n_id, target_id=tgt,
                                        kind='IMPLEMENTS', confidence=conf,
                                    ))
                        for c in node.children:
                            scan_heritage(c)
                    scan_heritage(ts_node)

            # CALLS within function/method bodies
            if kind == "function" or ts_node.type == "method_definition":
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

            # TYPE_OF from parameter type annotations
            params = ts_node.child_by_field_name('parameters')
            if params:
                for param in params.children:
                    # required_parameter / optional_parameter have type annotations
                    if 'parameter' in param.type:
                        type_ann = param.child_by_field_name('type')
                        type_name = _first_identifier(type_ann)
                        if type_name and type_name not in _SKIP_TYPES:
                            conf = 'EXTRACTED' if type_name in local_symbols else 'INFERRED'
                            tgt = local_symbols.get(type_name, f"typescript:type:{type_name}")
                            edges.append(ExtractedEdge(
                                source_id=n_id, target_id=tgt,
                                kind='TYPE_OF', confidence=conf,
                            ))

            # RETURNS from return type annotation
            ret = ts_node.child_by_field_name('return_type')
            ret_name = _first_identifier(ret)
            if ret_name and ret_name not in _SKIP_TYPES:
                conf = 'EXTRACTED' if ret_name in local_symbols else 'INFERRED'
                tgt = local_symbols.get(ret_name, f"typescript:type:{ret_name}")
                edges.append(ExtractedEdge(
                    source_id=n_id, target_id=tgt,
                    kind='RETURNS', confidence=conf,
                ))

            nodes.append(ExtractedNode(
                node_id=n_id, kind=kind, name=node_name,
                file_path=rel_path, language="typescript",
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
                target_id = f"typescript:module:{import_target}"
                edges.append(ExtractedEdge(source_id=file_id, target_id=target_id, kind="IMPORTS"))

        return nodes, edges
