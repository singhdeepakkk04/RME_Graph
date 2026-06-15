"""Read-only graph analysis queries shared by the CLI and MCP server.

Everything here is pure SQLite (plus a small in-Python BFS for shortest_path),
so importing this module is cheap and has no heavy third-party dependencies.
All functions are read-only and safe to call on any indexed database.
"""

from rme_graph.analysis.queries import (
    god_nodes,
    graph_stats,
    community_members,
    neighbors,
    shortest_path,
    resolve_node,
    expand_results,
    pack_context,
)

__all__ = [
    "god_nodes",
    "graph_stats",
    "community_members",
    "neighbors",
    "shortest_path",
    "resolve_node",
    "expand_results",
    "pack_context",
]
