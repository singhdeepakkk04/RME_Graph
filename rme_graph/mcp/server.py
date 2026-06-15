import sys
import json
from typing import Any, Dict
from rme_graph.storage.db import Database
from rme_graph.impact.traversal import ImpactScorer
from rme_graph import analysis
from rme_graph.security import sanitize_model_text, MODEL_TEXT_NOTICE, is_test_file

# Mirror of the enricher's allowed criticality values; an untrusted DB could
# hold anything in this column, so we never render it verbatim.
_VALID_CRITICALITY = frozenset({"high", "medium", "low"})

# MCP protocol version this server declares
_PROTOCOL_VERSION = "2024-11-05"

# Hard ceiling on result counts. An agent (or a prompt-injected agent)
# requesting limit=10**9 must not be able to dump the whole DB into context.
_MAX_LIMIT = 200


def _clamp_limit(value, default: int) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(v, _MAX_LIMIT))


_TOOLS = [
    {
        "name": "query_graph",
        "description": (
            "Search the RME knowledge graph for files and symbols relevant to a "
            "question (natural language is fine). Returns ranked file:line "
            "pointers with a one-line purpose when available. Set expand=true "
            "to also get the 1-hop edges of the top hits — often enough to "
            "answer architecture questions without reading any file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Natural language question or keyword(s) to search for"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 15, max: 200)",
                    "default": 15
                },
                "expand": {
                    "type": "boolean",
                    "description": "Include 1-hop neighbor edges for the top 3 hits",
                    "default": False
                }
            },
            "required": ["question"]
        }
    },
    {
        "name": "pack_context",
        "description": (
            "One-shot context assembly: returns the most relevant source "
            "snippets for a question, ranked by relevance and architectural "
            "centrality, concatenated within a token budget you control. Use "
            "this instead of query+multiple file reads when you need the "
            "actual code, not just pointers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "What you need context about"
                },
                "token_budget": {
                    "type": "integer",
                    "description": "Approximate max tokens to return (default 4000, max 16000)",
                    "default": 4000
                }
            },
            "required": ["question"]
        }
    },
    {
        "name": "get_impact",
        "description": (
            "Analyze the blast radius of changing one or more files. "
            "Uses BFS graph traversal combined with historical co-change scores. "
            "Returns impacted nodes ranked by score with confidence levels."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of file paths (relative to repo root) that are being changed"
                }
            },
            "required": ["file_paths"]
        }
    },
    {
        "name": "get_co_change",
        "description": (
            "Return files that historically change together with the given file, "
            "ranked by co-change score (0.0–1.0). Requires git history to have been mined."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path of the file to look up co-change partners for"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results (default: 10)",
                    "default": 10
                }
            },
            "required": ["file_path"]
        }
    },
    {
        "name": "get_tests",
        "description": (
            "Find test files that cover a given source file by traversing "
            "inbound graph edges from nodes in test files to nodes in the target file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path of the source file to find tests for"
                }
            },
            "required": ["file_path"]
        }
    },
    {
        "name": "get_node",
        "description": (
            "Return full details for a specific node by its ID, including "
            "raw source, semantic summary, and all connected edges."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {
                    "type": "string",
                    "description": "The unique node ID (e.g. 'python:src/auth.py:function:authenticate')"
                }
            },
            "required": ["node_id"]
        }
    },
    {
        "name": "god_nodes",
        "description": (
            "List the most architecturally central nodes (god nodes) ranked by "
            "betweenness centrality — the load-bearing abstractions whose change "
            "has the widest blast radius. Falls back to degree ranking if "
            "clustering has not been run."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of nodes to return (default: 10)",
                    "default": 10
                }
            }
        }
    },
    {
        "name": "graph_stats",
        "description": (
            "Return summary statistics for the whole graph: node/edge counts, "
            "languages, node and edge kind breakdowns, edge confidence "
            "distribution, community count and god-node count. Useful for "
            "orienting before deeper queries."
        ),
        "inputSchema": {"type": "object", "properties": {}}
    },
    {
        "name": "get_community",
        "description": (
            "List all nodes belonging to a community (a tightly-coupled cluster "
            "of files/symbols), ordered by centrality. Community IDs come from "
            "graph_stats / clustering output."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "community_id": {
                    "type": "integer",
                    "description": "The community ID to list members for"
                }
            },
            "required": ["community_id"]
        }
    },
    {
        "name": "get_neighbors",
        "description": (
            "Return the direct (1-hop) neighbors of a node with edge kind, "
            "direction and confidence. Optionally filter by relation kind "
            "(e.g. CALLS, IMPORTS, INHERITS)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "The node ID to expand"},
                "relation": {
                    "type": "string",
                    "description": "Optional edge-kind filter (e.g. 'CALLS')"
                },
                "direction": {
                    "type": "string",
                    "description": "'out', 'in', or 'both' (default: both)",
                    "default": "both"
                }
            },
            "required": ["node_id"]
        }
    },
    {
        "name": "shortest_path",
        "description": (
            "Find the shortest relationship chain between two named concepts "
            "(functions, classes, files). Returns each hop with its relation "
            "kind and direction — answers 'how does X reach Y?'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Source node name or ID"},
                "target": {"type": "string", "description": "Target node name or ID"},
                "max_hops": {
                    "type": "integer",
                    "description": "Maximum hops to search (default: 8)",
                    "default": 8
                }
            },
            "required": ["source", "target"]
        }
    },
]

# Every RME tool is a pure read of the local graph DB. Declaring that lets
# clients (Claude Code et al.) skip permission prompts, which is the
# difference between agents using these tools constantly or not at all.
for _t in _TOOLS:
    _t["annotations"] = {"readOnlyHint": True}


class McpServer:
    """JSON-RPC 2.0 Model Context Protocol server running over standard I/O.

    Implements the MCP spec (protocol version 2024-11-05) so any compliant
    AI agent (Claude Code, Cursor, Windsurf, etc.) can connect directly.
    """

    def __init__(self, db: Database):
        self.db = db

    def run(self):
        print("RME MCP server ready (JSON-RPC 2.0)", file=sys.stderr)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            response = self._handle_line(line)
            if response is not None:
                print(json.dumps(response))
                sys.stdout.flush()

    # ------------------------------------------------------------------
    # Internal dispatch
    # ------------------------------------------------------------------

    def _handle_line(self, line: str) -> Dict | None:
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            return self._error(None, -32700, f"Parse error: {exc}")

        if not isinstance(req, dict):
            return self._error(None, -32600, "Invalid request: must be a JSON object")

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        try:
            result = self._dispatch(method, params)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except _McpMethodNotFound as exc:
            return self._error(req_id, -32601, str(exc))
        except _McpInvalidParams as exc:
            return self._error(req_id, -32602, str(exc))
        except Exception as exc:
            return self._error(req_id, -32603, f"Internal error: {exc}")

    def _dispatch(self, method: str, params: Dict) -> Any:
        if method == "initialize":
            return self._initialize(params)
        if method == "tools/list":
            return {"tools": _TOOLS}
        if method == "tools/call":
            return self._tools_call(params)
        # Notification methods (no response needed per spec, but we handle gracefully)
        if method == "notifications/initialized":
            return None
        raise _McpMethodNotFound(f"Method not found: {method!r}")

    # ------------------------------------------------------------------
    # MCP lifecycle
    # ------------------------------------------------------------------

    def _initialize(self, params: Dict) -> Dict:
        return {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "rme",
                "version": "0.1.0"
            }
        }

    # ------------------------------------------------------------------
    # Tool dispatch
    # ------------------------------------------------------------------

    def _tools_call(self, params: Dict) -> Dict:
        name = params.get("name")
        args = params.get("arguments") or {}

        if name == "query_graph":
            return self._tool_query_graph(args)
        if name == "pack_context":
            return self._tool_pack_context(args)
        if name == "get_impact":
            return self._tool_get_impact(args)
        if name == "get_co_change":
            return self._tool_get_co_change(args)
        if name == "get_tests":
            return self._tool_get_tests(args)
        if name == "get_node":
            return self._tool_get_node(args)
        if name == "god_nodes":
            return self._tool_god_nodes(args)
        if name == "graph_stats":
            return self._tool_graph_stats(args)
        if name == "get_community":
            return self._tool_get_community(args)
        if name == "get_neighbors":
            return self._tool_get_neighbors(args)
        if name == "shortest_path":
            return self._tool_shortest_path(args)

        raise _McpMethodNotFound(f"Unknown tool: {name!r}")

    def _text_result(self, text: str) -> Dict:
        """Wrap a plain text result in the MCP content envelope."""
        return {"content": [{"type": "text", "text": text}]}

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _tool_query_graph(self, args: Dict) -> Dict:
        question = args.get("question")
        if not question:
            raise _McpInvalidParams("'question' is required")
        limit = _clamp_limit(args.get("limit"), 15)
        expand = bool(args.get("expand", False))

        results = self.db.search_nodes(question, limit=limit)
        if not results:
            return self._text_result(
                f"No results found for: {question}\n"
                "Tip: try fewer / more specific words, or 'graph_stats' to orient."
            )

        lines = [f"Results for '{question}':\n"]
        for r in results:
            span = f"{r['line_start']}-{r['line_end']}" if r.get("line_end") else str(r['line_start'])
            line = f"  {r['file_path']}:{span}  [{r['kind']}]  {r['name']}"
            extras = []
            if r.get("is_god_node"):
                extras.append("god node")
            if r.get("criticality") in ("high", "medium"):
                extras.append(f"criticality: {r['criticality']}")
            if extras:
                line += f"  ({', '.join(extras)})"
            lines.append(line)
            purpose = sanitize_model_text(r.get("purpose"), 300)
            if purpose:
                lines.append(f"      {purpose}  {MODEL_TEXT_NOTICE}")

        if expand:
            top_ids = [r["id"] for r in results[:3]]
            expansions = analysis.expand_results(self.db, top_ids, per_direction=5)
            for r in results[:3]:
                edges = expansions.get(r["id"], [])
                if not edges:
                    continue
                lines.append(f"\n  {r['name']} wiring:")
                for e in edges:
                    arrow = f"--[{e['kind']}]-->" if e["direction"] == "out" else f"<--[{e['kind']}]--"
                    lines.append(f"    {arrow} {e['name'] or '?'}  ({e['file_path'] or '?'})")

        return self._text_result("\n".join(lines))

    def _tool_pack_context(self, args: Dict) -> Dict:
        question = args.get("question")
        if not question:
            raise _McpInvalidParams("'question' is required")
        budget = args.get("token_budget", 4000)

        packed = analysis.pack_context(self.db, question, token_budget=budget)
        if not packed["sections"]:
            return self._text_result(f"No relevant source found for: {question}")
        header = (
            f"Context pack for '{question}' "
            f"(~{packed['estimated_tokens']} tokens, {len(packed['sections'])} snippets):\n"
        )
        return self._text_result(header + "\n" + packed["text"])

    def _tool_get_impact(self, args: Dict) -> Dict:
        file_paths = args.get("file_paths")
        if not file_paths or not isinstance(file_paths, list):
            raise _McpInvalidParams("'file_paths' must be a non-empty list of strings")

        scorer = ImpactScorer(self.db)
        report = scorer.analyze_impact(file_paths)

        if not report["impacted"]:
            return self._text_result(
                f"No downstream impact found for: {', '.join(file_paths)}"
            )

        lines = [f"Impact analysis for: {', '.join(file_paths)}\n"]
        lines.append(f"  {'Score':>6}  {'Conf':>6}  File  (symbol)")
        lines.append(f"  {'------':>6}  {'------':>6}  ----")
        for item in report["impacted"]:
            lines.append(
                f"  {item['score']:>6.3f}  {item['confidence']:>6}  "
                f"{item['file']}  ({item['name']})"
            )
        return self._text_result("\n".join(lines))

    def _tool_get_co_change(self, args: Dict) -> Dict:
        file_path = args.get("file_path")
        if not file_path:
            raise _McpInvalidParams("'file_path' is required")
        limit = _clamp_limit(args.get("limit"), 10)

        cursor = self.db.execute('''
            SELECT
                CASE WHEN file_a = ? THEN file_b ELSE file_a END AS partner_file,
                conditional_score,
                raw_count
            FROM co_change_scores
            WHERE file_a = ? OR file_b = ?
            ORDER BY conditional_score DESC
            LIMIT ?
        ''', (file_path, file_path, file_path, limit))
        rows = cursor.fetchall()

        if not rows:
            return self._text_result(
                f"No co-change data for: {file_path}\n"
                "Tip: run 'rme index' to mine git history first."
            )

        lines = [f"Co-change partners for '{file_path}':\n"]
        lines.append(f"  {'Score':>6}  {'Commits':>7}  File")
        for row in rows:
            lines.append(
                f"  {row['conditional_score']:>6.3f}  {row['raw_count']:>7}  {row['partner_file']}"
            )
        return self._text_result("\n".join(lines))

    def _tool_get_tests(self, args: Dict) -> Dict:
        file_path = args.get("file_path")
        if not file_path:
            raise _McpInvalidParams("'file_path' is required")

        cursor = self.db.execute(
            "SELECT id FROM nodes WHERE file_path = ?", (file_path,)
        )
        target_ids = [row['id'] for row in cursor.fetchall()]

        if not target_ids:
            return self._text_result(f"No nodes found for file: {file_path}")

        # Pull all files with an inbound edge into the target, then filter for
        # true test files in Python. The old SQL used '%test%' which matched
        # 'latest_prices.py' / 'contest.py' — is_test_file checks path segments
        # and filename conventions instead (#5).
        placeholders = ",".join("?" * len(target_ids))
        cursor = self.db.execute(f'''
            SELECT DISTINCT n.file_path
            FROM edges e
            JOIN nodes n ON e.source_id = n.id
            WHERE e.target_id IN ({placeholders})
        ''', tuple(target_ids))
        test_files = [row['file_path'] for row in cursor.fetchall()
                      if is_test_file(row['file_path'])]

        if not test_files:
            return self._text_result(f"No test files found covering: {file_path}")

        lines = [f"Test files covering '{file_path}':\n"]
        for tf in sorted(test_files):
            lines.append(f"  {tf}")
        return self._text_result("\n".join(lines))

    def _tool_get_node(self, args: Dict) -> Dict:
        node_id = args.get("node_id")
        if not node_id:
            raise _McpInvalidParams("'node_id' is required")

        cursor = self.db.execute(
            "SELECT * FROM nodes WHERE id = ?", (node_id,)
        )
        node = cursor.fetchone()
        if not node:
            return self._text_result(f"Node not found: {node_id}")

        cursor = self.db.execute(
            "SELECT * FROM semantic_cache WHERE node_id = ?", (node_id,)
        )
        sem = cursor.fetchone()

        cursor = self.db.execute(
            "SELECT target_id, kind, weight, confidence FROM edges WHERE source_id = ?",
            (node_id,)
        )
        outgoing = [dict(r) for r in cursor.fetchall()]

        cursor = self.db.execute(
            "SELECT source_id, kind, weight, confidence FROM edges WHERE target_id = ?",
            (node_id,)
        )
        incoming = [dict(r) for r in cursor.fetchall()]

        lines = [
            f"Node: {node['name']}  [{node['kind']}]",
            f"File: {node['file_path']}  lines {node['line_start']}-{node['line_end']}",
            f"Language: {node['language']}",
        ]
        if sem:
            # These fields are LLM-generated from (possibly hostile) source
            # code — sanitize and flag as untrusted before they enter the
            # agent's context (see security.sanitize_model_text).
            crit = sem["criticality"] if sem["criticality"] in _VALID_CRITICALITY else "low"
            lines += [
                "",
                f"AI summary {MODEL_TEXT_NOTICE}:",
                f"  Domain: {sanitize_model_text(sem['domain'], 120)}",
                f"  Purpose: {sanitize_model_text(sem['purpose'], 300)}",
                f"  Criticality: {crit}",
                f"  Side effects: {sanitize_model_text(sem['side_effects'], 200)}",
            ]
        if outgoing:
            lines.append(f"\nOutgoing edges ({len(outgoing)}):")
            for e in outgoing[:20]:
                lines.append(f"  --[{e['kind']}]--> {e['target_id']}  ({e['confidence']})")
        if incoming:
            lines.append(f"\nIncoming edges ({len(incoming)}):")
            for e in incoming[:20]:
                lines.append(f"  <--[{e['kind']}]-- {e['source_id']}  ({e['confidence']})")

        return self._text_result("\n".join(lines))

    # ------------------------------------------------------------------
    # Tool implementations — graph analysis (read-only)
    # ------------------------------------------------------------------

    def _tool_god_nodes(self, args: Dict) -> Dict:
        limit = _clamp_limit(args.get("limit"), 10)
        rows = analysis.god_nodes(self.db, limit=limit)
        if not rows:
            return self._text_result(
                "No god nodes found. Run 'rme index' or 'rme cluster' first."
            )
        lines = ["God nodes (highest blast radius):\n"]
        lines.append(f"  {'Betweenness':>11}  {'PageRank':>9}  {'Deg':>4}  Node")
        for r in rows:
            lines.append(
                f"  {r.get('betweenness', 0.0):>11.4f}  {r.get('pagerank', 0.0):>9.4f}  "
                f"{r.get('degree', 0):>4}  {r['name']}  [{r['kind']}]"
            )
        return self._text_result("\n".join(lines))

    def _tool_graph_stats(self, args: Dict) -> Dict:
        s = analysis.graph_stats(self.db)
        lines = [
            "Graph statistics:\n",
            f"  Nodes:        {s['total_nodes']}",
            f"  Edges:        {s['total_edges']}",
            f"  Files:        {s['files']}",
            f"  Languages:    {', '.join(s['languages']) or '(none)'}",
            f"  Communities:  {s['communities']}",
            f"  God nodes:    {s['god_nodes']}",
        ]
        if s["nodes_by_kind"]:
            lines.append("\n  Node kinds:")
            for kind, n in s["nodes_by_kind"].items():
                lines.append(f"    {n:>6}  {kind}")
        if s["edges_by_kind"]:
            lines.append("\n  Edge kinds:")
            for kind, n in s["edges_by_kind"].items():
                lines.append(f"    {n:>6}  {kind}")
        if s["edge_confidence"]:
            lines.append("\n  Edge confidence:")
            for conf, n in s["edge_confidence"].items():
                lines.append(f"    {n:>6}  {conf}")
        return self._text_result("\n".join(lines))

    def _tool_get_community(self, args: Dict) -> Dict:
        if "community_id" not in args:
            raise _McpInvalidParams("'community_id' is required")
        try:
            cid = int(args["community_id"])
        except (TypeError, ValueError):
            raise _McpInvalidParams("'community_id' must be an integer")

        members = analysis.community_members(self.db, cid)
        if not members:
            return self._text_result(f"No nodes found in community {cid}.")
        lines = [f"Community {cid} — {len(members)} members:\n"]
        for m in members:
            flag = " *god*" if m.get("is_god_node") else ""
            lines.append(f"  {m['file_path']}  [{m['kind']}]  {m['name']}{flag}")
        return self._text_result("\n".join(lines))

    def _tool_get_neighbors(self, args: Dict) -> Dict:
        node_id = args.get("node_id")
        if not node_id:
            raise _McpInvalidParams("'node_id' is required")
        relation = args.get("relation")
        direction = args.get("direction", "both")
        if direction not in ("out", "in", "both"):
            raise _McpInvalidParams("'direction' must be 'out', 'in', or 'both'")

        result = analysis.neighbors(self.db, node_id, relation=relation, direction=direction)
        out, inc = result["outgoing"], result["incoming"]
        if not out and not inc:
            return self._text_result(f"No neighbors found for: {node_id}")

        lines = [f"Neighbors of {node_id}:"]
        if out:
            lines.append(f"\n  Outgoing ({len(out)}):")
            for e in out[:50]:
                lines.append(f"    --[{e['kind']}]--> {e['name'] or e['id']}  ({e['confidence']})")
        if inc:
            lines.append(f"\n  Incoming ({len(inc)}):")
            for e in inc[:50]:
                lines.append(f"    <--[{e['kind']}]-- {e['name'] or e['id']}  ({e['confidence']})")
        return self._text_result("\n".join(lines))

    def _tool_shortest_path(self, args: Dict) -> Dict:
        source = args.get("source")
        target = args.get("target")
        if not source or not target:
            raise _McpInvalidParams("'source' and 'target' are required")
        max_hops = max(1, min(int(args.get("max_hops", 8) or 8), 20))

        result = analysis.shortest_path(self.db, source, target, max_hops=max_hops)
        if "error" in result and not result.get("path"):
            return self._text_result(result["error"])

        src = result["source"]["name"]
        steps = result["path"]
        lines = [f"Shortest path ({result['hops']} hops): {src} -> {result['target']['name']}\n"]
        chain = src
        for step in steps:
            arrow = "--" if step["direction"] == "->" else "<-"
            to_node = self.db.execute(
                "SELECT name FROM nodes WHERE id = ?", (step["to"],)
            ).fetchone()
            to_name = to_node["name"] if to_node else step["to"]
            chain += f" {arrow}[{step['kind']}]{arrow} {to_name}"
        lines.append("  " + chain)
        return self._text_result("\n".join(lines))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _error(req_id, code: int, message: str) -> Dict:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message}
        }


class _McpMethodNotFound(Exception):
    pass


class _McpInvalidParams(Exception):
    pass
