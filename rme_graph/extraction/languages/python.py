from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from tree_sitter import Language, Parser, Node
import tree_sitter_python as tspython

from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge
from rme_graph.extraction.db_parser import DBExtractor

# ---------------------------------------------------------------------------
# Filter sets — names that produce noise if treated as cross-file call targets
# ---------------------------------------------------------------------------

_SKIP_CALLS = frozenset({
    'print', 'len', 'range', 'list', 'dict', 'str', 'int', 'float', 'bool',
    'tuple', 'set', 'frozenset', 'open', 'max', 'min', 'sum', 'zip',
    'enumerate', 'map', 'filter', 'sorted', 'reversed', 'hasattr', 'getattr',
    'setattr', 'delattr', 'isinstance', 'issubclass', 'type', 'repr',
    'hash', 'id', 'dir', 'vars', 'super', 'property', 'classmethod',
    'staticmethod', 'abs', 'round', 'format', 'input', 'any', 'all',
    'next', 'iter', 'chr', 'ord', 'hex', 'bin', 'oct', 'bytes',
    'bytearray', 'complex', 'eval', 'exec', 'compile', 'globals', 'locals',
    'NotImplementedError', 'ValueError', 'TypeError', 'KeyError',
    'IndexError', 'AttributeError', 'Exception', 'RuntimeError',
    'OSError', 'StopIteration', 'AssertionError', 'ImportError',
    # Ubiquitous method names — not worth cross-file edges
    'append', 'extend', 'insert', 'remove', 'pop', 'clear', 'copy',
    'update', 'items', 'keys', 'values', 'get', 'setdefault',
    'startswith', 'endswith', 'strip', 'split', 'join', 'replace',
    'encode', 'decode', 'upper', 'lower', 'write', 'read',
    'close', 'flush', 'commit', 'rollback', 'send', 'recv',
})

# Types that should not generate TYPE_OF / RETURNS edges
_SKIP_TYPES = frozenset({
    'int', 'str', 'float', 'bool', 'bytes', 'list', 'dict', 'tuple',
    'set', 'frozenset', 'type', 'object', 'None', 'Any', 'Optional',
    'List', 'Dict', 'Tuple', 'Set', 'FrozenSet', 'Union', 'Literal',
    'ClassVar', 'Final', 'Callable', 'Awaitable', 'Coroutine',
    'AsyncIterator', 'AsyncGenerator', 'Generator', 'Iterator',
    'Iterable', 'Sequence', 'Mapping', 'MutableMapping', 'IO',
    'T', 'K', 'V', 'S', 'E', 'R',
})

# AST node types that mark a function / class boundary while walking up
_BOUNDARY = frozenset({
    'function_definition', 'class_definition', 'module',
})


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------

def _decode(node: Optional[Node]) -> str:
    if node is None:
        return ''
    return node.text.decode('utf-8', errors='replace')


def _call_context(call_node: Node) -> str:
    """Walk up the parent chain to classify the syntactic context of a call."""
    parent = call_node.parent
    while parent is not None:
        t = parent.type
        if t == 'return_statement':
            return 'return'
        if t in ('if_statement', 'elif_clause', 'while_statement',
                 'for_statement', 'assert_statement'):
            return 'condition'
        if t == 'with_statement':
            return 'with'
        if t == 'raise_statement':
            return 'raise'
        if t in ('yield', 'yield_expression'):
            return 'yield'
        if t in ('assignment', 'augmented_assignment', 'named_expression'):
            return 'assignment'
        if t in _BOUNDARY:
            break
        parent = parent.parent
    return 'direct'


def _collect_calls(body: Node) -> List[Tuple[str, str, bool]]:
    """
    Walk a function/method body and return all call expressions as
    (callee_name, call_context, is_awaited).

    Does NOT recurse into nested function or class definitions — those
    are handled as separate top-level nodes.
    """
    results: List[Tuple[str, str, bool]] = []

    def walk(node: Node) -> None:
        if node.type in ('function_definition', 'class_definition', 'lambda'):
            return

        if node.type == 'call':
            func = node.child_by_field_name('function')
            callee: Optional[str] = None
            if func is not None:
                if func.type == 'identifier':
                    callee = _decode(func)
                elif func.type == 'attribute':
                    attr = func.child_by_field_name('attribute')
                    if attr:
                        callee = _decode(attr)

            if callee:
                ctx = _call_context(node)
                is_awaited = (node.parent is not None
                              and node.parent.type == 'await')
                results.append((callee, ctx, is_awaited))

        for child in node.children:
            walk(child)

    walk(body)
    return results


def _first_identifier(node: Optional[Node]) -> Optional[str]:
    """Find the first identifier text anywhere inside a node subtree."""
    if node is None:
        return None
    if node.type == 'identifier':
        return _decode(node)
    for child in node.children:
        found = _first_identifier(child)
        if found:
            return found
    return None


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class PythonExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return "python"

    @property
    def extensions(self) -> List[str]:
        return [".py", ".pyi"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        lang = Language(tspython.language())
        parser = Parser(lang)
        tree = parser.parse(source)

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []

        rel_path = file_path.as_posix()
        file_id = f"python:{rel_path}:file"

        nodes.append(ExtractedNode(
            node_id=file_id, kind="file", name=file_path.name,
            file_path=rel_path, language="python",
            line_start=1, line_end=max(1, len(source.splitlines())),
            raw_source=source.decode('utf-8', errors='replace'),
        ))

        # ── Tree-sitter query (same patterns as before + async functions) ──
        query_str = """
        (function_definition name: (identifier) @name) @def
        (class_definition name: (identifier) @name) @def
        (import_statement name: (dotted_name) @import) @import_def
        (import_from_statement module_name: (dotted_name) @from_import) @import_def
        """
        from tree_sitter import Query, QueryCursor
        query = Query(lang, query_str)
        cursor = QueryCursor(query)
        captures = cursor.captures(tree.root_node)

        # ── First pass: collect definition nodes + build local symbol table ──
        # local_symbols: name → node_id (for same-file call resolution)
        local_symbols: Dict[str, str] = {}
        def_nodes: List[Tuple[Node, str, str]] = []  # (ts_node, kind, n_id)

        for capture_name, ts_nodes in captures.items():
            if capture_name != "def":
                continue
            for ts_node in ts_nodes:
                kind = ("class"
                        if ts_node.type == "class_definition"
                        else "function")
                name_child = next(
                    (c for c in ts_node.children if c.type == "identifier"),
                    None,
                )
                node_name = _decode(name_child) if name_child else "anonymous"
                n_id = f"python:{rel_path}:{kind}:{node_name}"
                local_symbols[node_name] = n_id
                def_nodes.append((ts_node, kind, n_id))

        # ── Second pass: create nodes + all edge types ──
        for ts_node, kind, n_id in def_nodes:
            name_child = next(
                (c for c in ts_node.children if c.type == "identifier"), None
            )
            node_name = _decode(name_child) if name_child else "anonymous"
            node_meta: Dict[str, Any] = {}

            # ── CONTAINS edge (file → function/class) ──
            edges.append(ExtractedEdge(source_id=file_id, target_id=n_id, kind="CONTAINS"))

            # ── DB CRUD detection (existing behaviour, unchanged) ──
            raw = ts_node.text.decode('utf8', errors='replace')
            crud_ops = DBExtractor.extract_crud(raw)
            for table_name, op_kind in crud_ops:
                db_node_id = f"db_table:{table_name}"
                nodes.append(ExtractedNode(
                    node_id=db_node_id, kind="db_table", name=table_name,
                    file_path="", language="sql", line_start=0, line_end=0,
                    raw_source="",
                ))
                edges.append(ExtractedEdge(
                    source_id=n_id, target_id=db_node_id,
                    kind=op_kind, confidence='INFERRED',
                ))

            # ── INHERITS edges (class only) ──
            if kind == "class":
                superclasses = ts_node.child_by_field_name('superclasses')
                if superclasses:
                    for sc in superclasses.children:
                        if sc.type == 'identifier':
                            base = _decode(sc)
                            if base in local_symbols:
                                edges.append(ExtractedEdge(
                                    source_id=n_id,
                                    target_id=local_symbols[base],
                                    kind='INHERITS',
                                    confidence='EXTRACTED',
                                ))
                            else:
                                edges.append(ExtractedEdge(
                                    source_id=n_id,
                                    target_id=f"python:class:{base}",
                                    kind='INHERITS',
                                    confidence='INFERRED',
                                ))

            # ── DECORATED_BY edges ──
            parent = ts_node.parent
            if parent is not None and parent.type == 'decorated_definition':
                for child in parent.children:
                    if child.type == 'decorator':
                        dec_name = _first_identifier(child)
                        if dec_name:
                            edges.append(ExtractedEdge(
                                source_id=n_id,
                                target_id=f"python:decorator:{dec_name}",
                                kind='DECORATED_BY',
                                confidence='INFERRED',
                            ))

            # ── TYPE_OF edges (parameter type annotations, functions only) ──
            if kind == "function":
                params = ts_node.child_by_field_name('parameters')
                if params:
                    for param in params.children:
                        if param.type in ('typed_parameter', 'typed_default_parameter'):
                            type_node = param.child_by_field_name('type')
                            type_name = _first_identifier(type_node)
                            if type_name and type_name not in _SKIP_TYPES:
                                if type_name in local_symbols:
                                    edges.append(ExtractedEdge(
                                        source_id=n_id,
                                        target_id=local_symbols[type_name],
                                        kind='TYPE_OF',
                                        confidence='EXTRACTED',
                                    ))
                                else:
                                    edges.append(ExtractedEdge(
                                        source_id=n_id,
                                        target_id=f"python:class:{type_name}",
                                        kind='TYPE_OF',
                                        confidence='INFERRED',
                                    ))

                # ── RETURNS edge (return type annotation) ──
                return_type = ts_node.child_by_field_name('return_type')
                ret_name = _first_identifier(return_type)
                if ret_name and ret_name not in _SKIP_TYPES:
                    if ret_name in local_symbols:
                        edges.append(ExtractedEdge(
                            source_id=n_id,
                            target_id=local_symbols[ret_name],
                            kind='RETURNS',
                            confidence='EXTRACTED',
                        ))
                    else:
                        edges.append(ExtractedEdge(
                            source_id=n_id,
                            target_id=f"python:class:{ret_name}",
                            kind='RETURNS',
                            confidence='INFERRED',
                        ))

                # ── CALLS edges (within-file EXTRACTED; cross-file pending) ──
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
                            pending.append({
                                'name': callee,
                                'context': ctx,
                                'awaited': awaited,
                            })
                    if pending:
                        node_meta['pending_calls'] = pending

            # ── Create the definition node ──
            nodes.append(ExtractedNode(
                node_id=n_id, kind=kind, name=node_name,
                file_path=rel_path, language="python",
                line_start=ts_node.start_point[0] + 1,
                line_end=ts_node.end_point[0] + 1,
                raw_source=raw,
                metadata=node_meta,
            ))

        # ── IMPORTS edges (unchanged) ──
        for capture_name, ts_nodes in captures.items():
            if capture_name not in ("import", "from_import"):
                continue
            for ts_node in ts_nodes:
                import_target = _decode(ts_node)
                target_id = f"python:module:{import_target}"
                edges.append(ExtractedEdge(
                    source_id=file_id, target_id=target_id, kind="IMPORTS",
                ))

        return nodes, edges
