from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tree_sitter import Language, Parser, Node
import tree_sitter_rust as tsrust

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge

_SKIP_CALLS = frozenset({
    'println', 'print', 'eprintln', 'eprint', 'format', 'panic',
    'assert', 'assert_eq', 'assert_ne', 'assert_matches',
    'todo', 'unimplemented', 'unreachable', 'dbg',
    'vec', 'box', 'rc', 'arc',
    'Ok', 'Err', 'Some', 'None', 'Result', 'Option',
    'unwrap', 'expect', 'unwrap_or', 'unwrap_or_else',
    'clone', 'into', 'from', 'as_ref', 'as_mut',
    'iter', 'iter_mut', 'into_iter', 'collect',
    'map', 'filter', 'fold', 'reduce', 'flat_map',
    'len', 'is_empty', 'push', 'pop', 'insert', 'remove',
    'get', 'contains', 'contains_key', 'entry',
    'to_string', 'to_owned', 'as_str', 'as_bytes',
    'new', 'default',
})

_BOUNDARY = frozenset({
    'function_item', 'closure_expression', 'source_file',
})


def _decode(node: Optional[Node]) -> str:
    return node.text.decode('utf-8', errors='replace') if node else ''


def _call_context(call_node: Node) -> str:
    parent = call_node.parent
    while parent is not None:
        t = parent.type
        if t == 'return_expression':
            return 'return'
        if t in ('if_expression', 'while_expression', 'for_expression',
                 'match_expression', 'match_arm'):
            return 'condition'
        if t == 'let_declaration':
            return 'assignment'
        if t == 'await_expression':
            return 'await'
        if t in _BOUNDARY:
            break
        parent = parent.parent
    return 'direct'


def _collect_calls(body: Node) -> List[Tuple[str, str, bool]]:
    results: List[Tuple[str, str, bool]] = []

    def walk(node: Node) -> None:
        if node.type in ('function_item', 'closure_expression'):
            return

        if node.type == 'call_expression':
            func = node.child_by_field_name('function')
            callee: Optional[str] = None
            if func is not None:
                if func.type == 'identifier':
                    callee = _decode(func)
                elif func.type == 'field_expression':
                    field = func.child_by_field_name('field')
                    if field:
                        callee = _decode(field)
                elif func.type == 'scoped_identifier':
                    # e.g., Module::function
                    name = func.child_by_field_name('name')
                    if name:
                        callee = _decode(name)

            if callee:
                ctx = _call_context(node)
                is_awaited = (node.parent is not None
                              and node.parent.type == 'await_expression')
                results.append((callee, ctx, is_awaited))

        # Also catch macro invocations (e.g., format!, vec!)
        if node.type == 'macro_invocation':
            macro_name_node = node.child_by_field_name('macro')
            if macro_name_node:
                macro_name = _decode(macro_name_node)
                if macro_name not in _SKIP_CALLS:
                    ctx = _call_context(node)
                    results.append((macro_name, ctx, False))

        for child in node.children:
            walk(child)

    walk(body)
    return results


class RustExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return "rust"

    @property
    def extensions(self) -> List[str]:
        return [".rs"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tsrust.language())
        parser = Parser(lang)
        tree = parser.parse(source)

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []

        rel_path = file_path.as_posix()
        file_id = f"rust:{rel_path}:file"

        nodes.append(ExtractedNode(
            node_id=file_id, kind="file", name=file_path.name,
            file_path=rel_path, language="rust",
            line_start=1, line_end=max(1, len(source.splitlines())),
            raw_source=source.decode('utf-8', errors='replace'),
        ))

        query_str = """
        (function_item name: (identifier) @name) @def
        (struct_item name: (type_identifier) @name) @def
        (enum_item name: (type_identifier) @name) @def
        (trait_item name: (type_identifier) @name) @def
        (impl_item type: (type_identifier) @name) @def
        (use_declaration argument: (_) @import) @import_def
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
                kind = ts_node.type.split("_")[0]  # function, struct, enum, trait, impl
                name_node = next(
                    (c for c in ts_node.children if "identifier" in c.type), None
                )
                node_name = _decode(name_node) if name_node else "anonymous"
                n_id = f"rust:{rel_path}:{kind}:{node_name}"
                local_symbols[node_name] = n_id
                def_nodes.append((ts_node, kind, n_id, node_name))

        # Second pass: emit nodes + edges
        for ts_node, kind, n_id, node_name in def_nodes:
            node_meta: Dict = {}
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))

            # IMPLEMENTS: impl TraitName for StructName
            if kind == "impl":
                trait_node = ts_node.child_by_field_name('trait')
                type_node = ts_node.child_by_field_name('type')
                if trait_node and type_node:
                    trait_name = _decode(trait_node).split('<')[0].strip()
                    struct_name = _decode(type_node).split('<')[0].strip()
                    struct_id = local_symbols.get(struct_name, f"rust:struct:{struct_name}")
                    trait_id = local_symbols.get(trait_name, f"rust:trait:{trait_name}")
                    edges.append(ExtractedEdge(
                        source_id=struct_id,
                        target_id=trait_id,
                        kind='IMPLEMENTS',
                        confidence='EXTRACTED' if trait_name in local_symbols else 'INFERRED',
                    ))

            # CALLS within function bodies
            if kind == "function":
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
                file_path=rel_path, language="rust",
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
                import_target = _decode(ts_node).replace(" ", "")
                target_id = f"rust:module:{import_target}"
                edges.append(ExtractedEdge(source_id=file_id, target_id=target_id, kind="IMPORTS"))

        return nodes, edges
