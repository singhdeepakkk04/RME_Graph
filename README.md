<div align="center">

# RME · Repository Memory Engine

**Your codebase, as a graph your AI agent can actually query.**

RME turns a repository into a precise, queryable knowledge graph so coding
agents answer in `file:line` pointers instead of reading whole files. The
result is the same answer for a fraction of the context, up to **33× fewer
tokens** per question on a real full-stack repo.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-227%20passing-2f855a)](#development)
[![SQLite](https://img.shields.io/badge/storage-SQLite-003B57?logo=sqlite&logoColor=white)](#how-it-works)
[![MCP](https://img.shields.io/badge/protocol-MCP-5eead4)](#use-it-from-an-agent)
[![License: MIT](https://img.shields.io/badge/license-MIT-555)](LICENSE)

</div>

---

## The problem

Ask an agent *"how does auth work?"* and it greps, then reads four files in
full: 40,000+ tokens, repeated every session because it has no memory of the
codebase. RME gives it a memory instead, a graph it can query for the exact
symbols, read only the lines that matter, and keep current as you edit.

```console
$ rme query "how does authentication and session handling work"

Results for 'how does authentication and session handling work':

  backend/app/db/session.py:1-27          [file]      session.py
  sdks/ez_ragify/_exceptions.py:26-27     [class]     AuthenticationError
  backend/app/core/rag/retrieval.py:356   [function]  query_project (god node)
  backend/app/db/session.py:25-27         [function]  get_db

# 561 tokens vs ~44,000 for grep-and-read  ->  78.7x fewer
```

## Highlights

- **Pointers, not file dumps.** Natural-language search returns ranked
  `file:line` hits with one-line purposes. Multi-word questions work, with
  BM25 ranking boosted by architectural centrality.
- **Free, deterministic builds.** Tree-sitter extraction across 9+ languages.
  Zero tokens, identical output every run. LLM enrichment is optional.
- **12 semantic edge types**, including `db_read` / `db_write` / `db_delete`,
  so an agent knows which functions touch which tables.
- **Impact, tests, and co-change.** Blast-radius analysis, test-coverage
  mapping, and git-mined change coupling, the three things an agent needs
  before it edits.
- **God nodes by betweenness centrality**, the real load-bearing symbols, not
  whatever utility is called the most.
- **Stays fresh for free.** A PostToolUse hook re-indexes after every edit, so
  the graph never goes stale mid-session.
- **SQLite storage.** Indexed lookups, real incremental updates, full-text
  search. Query cost does not grow with graph size.
- **Exports everywhere.** GraphML, Mermaid, Neo4j, Obsidian, SVG, Canvas.

## Install

```bash
pip install rme-graph
```

## Quickstart

```bash
rme init            # set up .rme/ in your repo
rme index           # build the graph (tree-sitter, no API key needed)
rme query "where is the auth middleware"
rme install         # wire RME into your AI agent (see below)
```

## How it works

A three-stage pipeline; the first two stages are free and instant.

| Stage | What happens | Cost |
|-------|--------------|------|
| **Extract** | Tree-sitter parses every file into nodes and 12 edge types (calls, imports, inheritance, decorators, DB read/write). | 0 tokens |
| **Enrich** *(optional)* | An LLM adds one-line purposes and domains to the architectural core (god nodes first). Batched, cached by content hash. | metered, see `rme cost` |
| **Query** | Your agent asks over CLI or MCP and gets pointers, impact, tests, and budgeted context. | tiny |

Everything is stored in a single `.rme/memory.db` SQLite database.

## CLI reference

| Command | Purpose |
|---------|---------|
| `rme query "<question>"` | Ranked `file:line` pointers. Add `--expand` for 1-hop wiring. |
| `rme pack "<question>"` | One-shot relevant source, within a token budget you set. |
| `rme impact <file>` | Blast radius of changing a file (BFS + git co-change). |
| `rme tests <file>` | Test files that cover a source file. |
| `rme cochange <file>` | Files that historically change together. |
| `rme god-nodes` | Most central symbols by betweenness centrality. |
| `rme neighbors <name>` | Direct callers / callees / imports of a symbol. |
| `rme path <a> <b>` | Shortest relationship chain between two symbols. |
| `rme enrich --top 150` | LLM-enrich the architectural core. |
| `rme export --format <fmt>` | GraphML, Mermaid, Neo4j, Obsidian, SVG, Canvas. |
| `rme serve` | Start the MCP server (stdio JSON-RPC). |
| `rme cost` | Token usage from enrichment runs. |

## Use it from an agent

```bash
rme install --platform all
```

This writes the instruction block your agent reads, registers the MCP server,
and installs an auto-refresh hook. The MCP server exposes `query_graph`,
`pack_context`, `get_impact`, `get_tests`, `get_neighbors`, `god_nodes` and
more, each annotated read-only so clients can skip permission prompts.

Supported out of the box: **Claude Code, Cursor, Windsurf, Gemini CLI, Codex**.

## LLM backends (for enrichment)

Auto-detected from the environment, or forced with `RME_LLM_BACKEND`:

`groq` · `claude` · `gemini` · `openai` · `deepseek` · `kimi` · `ollama` ·
`claude-cli` (uses your Claude Code subscription, no API key).

## Security

The graph is treated as a trust boundary. LLM-generated text is sanitized
before it reaches an agent's context, graphs built on another machine are
flagged as untrusted, MCP result sizes are clamped, and all SQL is
parameterized.

## Development

```bash
pip install -e .
pip install pytest
pytest            # 227 tests
```

## License

MIT. See [LICENSE](LICENSE).
