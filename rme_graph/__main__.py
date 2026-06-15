import sys
import click
from pathlib import Path
from rme_graph.config import RmeConfig
from rme_graph.storage.db import Database
from rme_graph.extraction.coordinator import ExtractionCoordinator
from rme_graph.historical.git_miner import GitMiner
from rme_graph.impact.traversal import ImpactScorer
from rme_graph.mcp.server import McpServer
from rme_graph.cluster.detector import CommunityDetector

def _git_head(root: Path):
    """Return the current git HEAD short hash, or None if unavailable."""
    import subprocess
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def _record_build_commit(db, root: Path):
    """Persist the commit the graph was built from (best effort), plus the
    machine that built it (DB provenance / trust marker, #3)."""
    head = _git_head(root)
    if head:
        db.set_meta("built_at_commit", head)
    from rme_graph import security
    security.stamp_build_provenance(db)


def _warn_if_untrusted_db(db):
    """Print a stderr warning if the graph DB was built elsewhere (#3)."""
    from rme_graph import security
    warning = security.db_trust_warning(db)
    if warning:
        click.echo(warning, err=True)


@click.group()
def main():
    """RME — Repository Memory Engine for AI coding agents."""
    pass

@main.command()
def init():
    """Initialize RME in the current repository."""
    root = Path.cwd()
    config = RmeConfig.detect(root)
    
    db = Database(config.db_path)
    db.connect()
    
    # Run SQLite schema migrations
    migrations_dir = Path(__file__).parent / "storage" / "migrations"
    db.run_migrations(migrations_dir)
    db.close()
    
    # Safely append to .gitignore
    gitignore = root / ".gitignore"
    if gitignore.exists():
        content = gitignore.read_text()
        if ".rme" not in content:
            with gitignore.open("a") as f:
                f.write("\n# RME specific\n.rme/\nmemory.db\n")
            
    click.echo("RME initialized. Run 'rme index' to build the knowledge graph.")

@main.command()
@click.option('--force', is_flag=True, help="Force full re-indexing")
@click.option('--no-semantic', is_flag=True, help="Skip LLM semantic enrichment")
@click.option('--incremental', is_flag=True,
              help="Fast structural-only update: re-extract changed files and "
                   "prune deleted ones, skipping git mining, LLM enrichment and "
                   "clustering. Used by the git post-commit hook.")
@click.option('--no-prune', is_flag=True,
              help="Do not remove graph data for files deleted from disk.")
@click.option('--postgres', default=None,
              help="PostgreSQL DSN: also ingest the live DB schema (tables + FKs).")
def index(force, no_semantic, incremental, no_prune, postgres):
    """Scan the repository and build the graph."""
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    # Apply any pending schema migrations so 'rme index' upgrades old DBs
    # in place (migrations are tracked and idempotent — cheap when current).
    migrations_dir = Path(__file__).parent / "storage" / "migrations"
    db.run_migrations(migrations_dir)

    click.echo("Starting structural AST extraction...")
    coord = ExtractionCoordinator(root, db, config.max_workers)
    coord.index_repository(force=force)

    # Keep the graph in sync with the working tree by dropping deleted files.
    if not no_prune:
        pruned = coord.prune_deleted_files()
        if pruned:
            click.echo(f"Pruned {pruned} deleted file(s) from the graph.")

    # Optional: ingest a live PostgreSQL schema (tables + foreign keys).
    if postgres:
        from rme_graph.ingest.postgres import ingest_postgres
        try:
            pg = ingest_postgres(db, postgres)
            click.echo(f"Ingested PostgreSQL schema: {pg['tables']} tables, "
                       f"{pg['foreign_keys']} foreign keys.")
        except RuntimeError as exc:
            click.echo(f"PostgreSQL ingestion skipped: {exc}")

    # Record the commit the graph was built from (for freshness reporting).
    _record_build_commit(db, root)

    # Incremental mode is the fast path for hooks/watch: structural update only.
    if incremental:
        click.echo("Incremental structural update complete.")
        db.close()
        return

    click.echo("Mining historical git commits for co-change scores...")
    miner = GitMiner(root, db, cochange_min_count=config.cochange_min_count)
    miner.mine_commits()

    # Semantic enrichment (skipped if --no-semantic or no LLM backend configured)
    if not no_semantic and config.llm_backend:
        click.echo(f"Running semantic enrichment ({config.llm_backend})...")
        from rme_graph.semantic.enricher import SemanticEnricher
        enricher = SemanticEnricher(db, config)
        enriched = enricher.enrich_nodes_bulk(
            kinds=("function", "class", "file"),
            max_nodes=500,
        )
        if enriched:
            click.echo(f"Enriched {enriched} nodes with LLM semantics.")
            concepts = enricher.extract_concepts()
            if concepts:
                click.echo(f"Created {concepts} concept nodes from domain groupings.")
    elif not no_semantic:
        click.echo("Semantic enrichment skipped (no LLM backend — "
                   "set ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY / OLLAMA_MODEL).")

    click.echo("Running community detection...")
    detector = CommunityDetector(db)
    assignments = detector.detect()
    if assignments:
        summary = detector.summary()
        algo = detector.used_algorithm
        click.echo(f"Found {len(summary)} communities across {len(assignments)} nodes "
                   f"[algorithm: {algo}].")
        gods = detector.god_nodes(limit=3)
        if gods:
            god_names = ", ".join(g['name'] for g in gods)
            click.echo(f"God nodes (highest impact): {god_names}")
    else:
        click.echo("Graph too small for community detection (need at least 2 nodes).")

    # Truncate the WAL so the next reader doesn't have to replay it.
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.commit()

    click.echo("Indexing successfully completed!")
    db.close()

@main.command()
@click.argument('files', nargs=-1)
def impact(files):
    """Analyze the blast radius of changing specific files."""
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    
    scorer = ImpactScorer(db, max_depth=config.impact_depth)
    report = scorer.analyze_impact(list(files))
    
    import json
    click.echo(json.dumps(report, indent=2))
    db.close()

@main.command()
def serve():
    """Start the Model Context Protocol (MCP) server."""
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    # This server feeds an agent's context directly — warn loudly (stderr) if
    # the graph was built on another machine and may be untrusted (#3).
    _warn_if_untrusted_db(db)

    server = McpServer(db)
    server.run()
    db.close()

@main.command()
@click.option('--no-open', is_flag=True,
              help="Write the HTML without launching a browser (for CI/headless/hooks).")
def visualize(no_open):
    """Generate (and, on a terminal, open) the architecture visualization."""
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    from rme_graph.viz.generator import Visualizer
    viz = Visualizer(db)
    output_path = root / "graph_visualization.html"
    viz.generate(output_path, open_browser=not no_open)

    db.close()

@main.command()
@click.option('--resolution', default=1.0, show_default=True,
              help="Resolution (>1 = more communities, <1 = fewer)")
@click.option('--algorithm', default='auto', show_default=True,
              type=click.Choice(['auto', 'leiden', 'infomap', 'louvain']),
              help="Community detection algorithm. 'auto' tries Leiden → Infomap → Louvain.")
@click.option('--max-size', default=0, show_default=True,
              help="Split communities larger than this (0 = disabled)")
def cluster(resolution, algorithm, max_size):
    """Detect structural communities using Leiden → Infomap → Louvain fallback chain.

    Communities represent tightly coupled groups of files/symbols.
    Stores results in node_communities, node_stats, and community_stats tables.
    Also runs automatically at the end of 'rme index'.

    Algorithms:\n
      leiden  — best quality, guarantees well-connected communities (requires leidenalg)\n
      infomap — directed-graph-aware via random-walk information theory (requires infomap)\n
      louvain — always available via networkx, good baseline\n
      auto    — tries leiden → infomap → louvain in order
    """
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    detector = CommunityDetector(db, algorithm=algorithm,
                                 resolution=resolution, max_community_size=max_size)
    assignments = detector.detect()

    if not assignments:
        click.echo("Graph too small for community detection (need at least 2 nodes).")
        db.close()
        return

    algo_used = detector.used_algorithm
    summary = detector.summary()
    click.echo(f"\nAlgorithm: {algo_used}  |  "
               f"{len(summary)} communities  |  {len(assignments)} nodes\n")

    click.echo(f"  {'Comm':>5}  {'Members':>7}  {'Cohesion':>8}  {'Coupling':>8}  Algorithm")
    click.echo(f"  {'-----':>5}  {'-------':>7}  {'--------':>8}  {'--------':>8}  ---------")
    for community_id, count, cohesion, coupling, alg in summary:
        click.echo(f"  {community_id:>5}  {count:>7}  {cohesion:>8.3f}  {coupling:>8.3f}  {alg}")

    # God nodes
    gods = detector.god_nodes(limit=5)
    if gods:
        click.echo(f"\nGod nodes (top betweenness — highest blast radius):\n")
        click.echo(f"  {'Node':<35}  {'Kind':<10}  {'Betweenness':>11}  {'PageRank':>9}")
        click.echo(f"  {'-'*35}  {'-'*10}  {'-'*11}  {'-'*9}")
        for g in gods:
            click.echo(f"  {g['name']:<35}  {g['kind']:<10}  "
                       f"{g['betweenness']:>11.4f}  {g['pagerank']:>9.4f}")

    # Surprising cross-community connections
    surprising = detector.surprising_connections(limit=5)
    if surprising:
        click.echo(f"\nSurprising cross-community connections:\n")
        for s in surprising:
            click.echo(f"  community {s['src_community']} → community {s['tgt_community']}  "
                       f"[{s['kind']}]  {s['source_id'].split(':')[-1]} → "
                       f"{s['target_id'].split(':')[-1]}")

    click.echo(f"\nTip: 'rme impact <file>' or 'rme query \"<question>\"' to explore.")
    db.close()


@main.command()
@click.argument('question')
@click.option('--limit', default=15, show_default=True, help="Max results to return")
@click.option('--expand', is_flag=True,
              help="Also show the 1-hop wiring (callers/callees) of the top 3 hits.")
def query(question, limit, expand):
    """Search the knowledge graph for relevant files and symbols.

    Natural-language questions work: terms are split, stopwords dropped,
    and results are ranked by name relevance and architectural centrality.

    Examples:\n
      rme query "how does authentication and session handling work"\n
      rme query "database connection pool"\n
      rme query "AuthMiddleware" --expand
    """
    from rme_graph import analysis
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    _warn_if_untrusted_db(db)

    results = db.search_nodes(question, limit=limit)

    if not results:
        db.close()
        click.echo(f"No results found for: {question}")
        return

    click.echo(f"Results for '{question}':\n")
    for r in results:
        span = (f"{r['line_start']}-{r['line_end']}"
                if r.get('line_end') else str(r['line_start']))
        line = f"  {r['file_path']}:{span}"
        suffix = f"[{r['kind']}]  {r['name']}"
        extras = []
        if r.get("is_god_node"):
            extras.append("god node")
        if r.get("criticality") in ("high", "medium"):
            extras.append(f"crit: {r['criticality']}")
        if extras:
            suffix += f"  ({', '.join(extras)})"
        click.echo(f"{line:<55}  {suffix}")
        # purpose is LLM-generated — sanitize before printing (it may come
        # from an untrusted graph DB; see rme_graph.security).
        from rme_graph.security import sanitize_model_text
        purpose = sanitize_model_text(r.get("purpose"), 200)
        if purpose:
            click.echo(f"{'':<57}  {purpose}")

    if expand:
        top_ids = [r["id"] for r in results[:3]]
        expansions = analysis.expand_results(db, top_ids, per_direction=5)
        for r in results[:3]:
            edges = expansions.get(r["id"], [])
            if not edges:
                continue
            click.echo(f"\n  {r['name']} wiring:")
            for e in edges:
                arrow = (f"--[{e['kind']}]-->" if e["direction"] == "out"
                         else f"<--[{e['kind']}]--")
                click.echo(f"    {arrow} {e['name'] or '?'}  ({e['file_path'] or '?'})")
    db.close()


@main.command()
@click.argument('question')
@click.option('--budget', default=4000, show_default=True,
              help="Approximate token budget for the returned context.")
def pack(question, budget):
    """Assemble the most relevant source snippets for a question, within a
    token budget — one command instead of query + several file reads.

    Example: rme pack "how is the JWT validated" --budget 3000
    """
    from rme_graph import analysis
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    _warn_if_untrusted_db(db)
    packed = analysis.pack_context(db, question, token_budget=budget)
    db.close()

    if not packed["sections"]:
        click.echo(f"No relevant source found for: {question}")
        return
    click.echo(f"Context pack (~{packed['estimated_tokens']} tokens, "
               f"{len(packed['sections'])} snippets):\n")
    click.echo(packed["text"])


@main.command()
@click.option('--quiet', is_flag=True, help="Suppress output (for hooks).")
def update(quiet):
    """Fast structural re-index of changed files (AST-only, no API cost).

    The freshness loop: run after editing code so the next query reflects
    reality. Unchanged files are skipped by content hash, so this takes
    seconds. Wired automatically into Claude Code via 'rme install'
    (PostToolUse hook) and into git via 'rme hook install'.
    """
    root = Path.cwd()
    config = RmeConfig.detect(root)
    if not config.db_path.exists():
        if not quiet:
            click.echo("No .rme/memory.db found. Run 'rme init && rme index' first.")
        return
    db = Database(config.db_path)
    db.connect()
    coord = ExtractionCoordinator(root, db, config.max_workers)
    coord.index_repository(force=False)
    pruned = coord.prune_deleted_files()
    _record_build_commit(db, root)
    db.close()
    if not quiet:
        msg = "Graph updated."
        if pruned:
            msg += f" Pruned {pruned} deleted file(s)."
        click.echo(msg)


@main.command()
@click.argument('file')
def tests(file):
    """Find which test files cover a given source file.

    Traverses the graph to find test nodes with edges pointing into the
    given file's nodes. Matches any file whose path contains 'test'.

    Example: rme tests src/auth.py
    """
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    # Find all node IDs that live in the target file
    cursor = db.execute(
        "SELECT id FROM nodes WHERE file_path = ?", (file,)
    )
    target_ids = {row['id'] for row in cursor.fetchall()}

    if not target_ids:
        click.echo(f"No nodes found for file: {file}")
        db.close()
        return

    # Source nodes of edges pointing INTO the target file's nodes; keep only
    # those whose file is genuinely a test file (path-segment / filename
    # convention, not a '%test%' substring — see rme_graph.security).
    from rme_graph.security import is_test_file
    placeholders = ",".join("?" * len(target_ids))
    cursor = db.execute(f'''
        SELECT DISTINCT n.file_path
        FROM edges e
        JOIN nodes n ON e.source_id = n.id
        WHERE e.target_id IN ({placeholders})
    ''', tuple(target_ids))
    test_files = [row['file_path'] for row in cursor.fetchall()
                  if is_test_file(row['file_path'])]
    db.close()

    if not test_files:
        click.echo(f"No test files found covering: {file}")
        return

    click.echo(f"Test files covering '{file}':\n")
    for tf in sorted(test_files):
        click.echo(f"  {tf}")


@main.command()
@click.argument('file')
@click.option('--limit', default=10, show_default=True, help="Max results to return")
def cochange(file, limit):
    """Show files that historically change together with a given file.

    Uses git commit history co-change scores. Run 'rme index' first to
    populate the data. Scores range 0.0-1.0 (higher = changes together more often).

    Example: rme cochange src/auth.py
    """
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    # Query both orderings of the pair since we store (a, b) with a < b lexicographically
    cursor = db.execute('''
        SELECT
            CASE WHEN file_a = ? THEN file_b ELSE file_a END AS partner_file,
            conditional_score,
            raw_count
        FROM co_change_scores
        WHERE file_a = ? OR file_b = ?
        ORDER BY conditional_score DESC
        LIMIT ?
    ''', (file, file, file, limit))
    rows = cursor.fetchall()
    db.close()

    if not rows:
        click.echo(f"No co-change data for: {file}")
        click.echo("Tip: run 'rme index' to mine git history first.")
        return

    click.echo(f"Files that change together with '{file}':\n")
    click.echo(f"  {'Score':>6}  {'Commits':>7}  File")
    click.echo(f"  {'------':>6}  {'-------':>7}  ----")
    for row in rows:
        click.echo(f"  {row['conditional_score']:>6.3f}  {row['raw_count']:>7}  {row['partner_file']}")


@main.command()
@click.option('--path', default=None,
              help="Directory to watch (default: current working directory)")
def watch(path):
    """Watch the repository for file changes and re-index incrementally.

    Keeps the knowledge graph fresh as you edit code — no need to re-run
    'rme index' manually after every change.

    Press Ctrl-C to stop.

    Example: rme watch
    """
    root = Path(path) if path else Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    from rme_graph.watch.watcher import RepoWatcher

    coord = ExtractionCoordinator(root, db, config.max_workers)

    click.echo(f"Watching {root} for changes (Ctrl-C to stop)...")
    try:
        watcher = RepoWatcher(root, db, coord)
    except RuntimeError as exc:
        click.echo(f"Error: {exc}")
        db.close()
        return

    watcher.start()
    try:
        watcher.join()
    finally:
        watcher.stop()
        db.close()


@main.command()
@click.option('--output', default=None,
              help="Output path (default: GRAPH_REPORT.md in project root)")
def report(output):
    """Generate GRAPH_REPORT.md — a human-readable architecture overview.

    Includes: god nodes, community breakdown with cohesion/coupling metrics,
    surprising cross-community connections, language/edge distribution,
    semantic domain summary (if enrichment ran), and suggested agent questions.

    Example: rme report
    """
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    out_path = Path(output) if output else root / "GRAPH_REPORT.md"

    from rme_graph.reports.generator import ReportGenerator
    gen = ReportGenerator(db, repo_root=root)
    gen.generate(out_path)
    db.close()

    click.echo(f"Report written to: {out_path}")


@main.command()
@click.option('--top', default=0, show_default=True,
              help="Only enrich the N most central pending nodes (0 = all, up to --max-nodes).")
@click.option('--max-nodes', default=500, show_default=True,
              help="Maximum nodes to enrich this run.")
@click.option('--batch-size', default=12, show_default=True,
              help="Nodes packed per LLM call (1 = legacy per-node calls).")
@click.option('--kinds', default='function,class,file', show_default=True,
              help="Comma-separated node kinds to enrich.")
@click.option('--token-budget', default=0, show_default=True,
              help="Stop once estimated input tokens exceed this (0 = no budget).")
def enrich(top, max_nodes, batch_size, kinds, token_budget):
    """Enrich nodes with LLM semantics (domain, purpose, criticality).

    Centrality-first: god nodes and high-betweenness symbols enrich before
    trivial helpers, so '--top 150' covers the architectural core of most
    repos at a fraction of full-repo cost. Nodes are batched per LLM call;
    results are cached by content hash, so re-runs only pay for changes.

    Backend comes from the environment (see 'rme cost' after a run):
    GROQ_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY,
    OLLAMA_MODEL, or RME_LLM_BACKEND=claude-cli for your Claude Code plan.

    Examples:\n
      rme enrich --top 150\n
      rme enrich --batch-size 10 --token-budget 50000
    """
    root = Path.cwd()
    config = RmeConfig.detect(root)
    if not config.llm_backend:
        click.echo("No LLM backend configured. Set GROQ_API_KEY, ANTHROPIC_API_KEY, "
                   "GEMINI_API_KEY, OPENAI_API_KEY, OLLAMA_MODEL, or "
                   "RME_LLM_BACKEND=claude-cli.")
        return
    db = Database(config.db_path)
    db.connect()

    from rme_graph.semantic.enricher import SemanticEnricher
    enricher = SemanticEnricher(db, config)
    kind_tuple = tuple(k.strip() for k in kinds.split(",") if k.strip())
    click.echo(f"Enriching via {config.llm_backend} "
               f"(top={top or 'all'}, batch={batch_size})...")
    count = enricher.enrich_nodes_bulk(
        kinds=kind_tuple, max_nodes=max_nodes, batch_size=batch_size,
        top=top, token_budget=token_budget,
    )
    if count:
        concepts = enricher.extract_concepts()
        click.echo(f"Enriched {count} node(s); {concepts} concept node(s) updated.")
        totals = enricher.flush_cost()
        if totals:
            click.echo(f"Tokens: {totals['input_tokens']:,} in / "
                       f"{totals['output_tokens']:,} out across {totals['calls']} call(s). "
                       "See .rme/cost.json.")
    else:
        click.echo("Nothing to enrich (all nodes current).")
    db.close()


@main.command("enrich-edges")
@click.option('--kind', default='CALLS', show_default=True,
              help="Edge kind to enrich (CALLS, INHERITS, …)")
@click.option('--limit', default=50, show_default=True,
              help="Maximum edges to enrich per run")
def enrich_edges(kind, limit):
    """Enrich edges with LLM-generated WHY/data-flow/coupling annotations.

    Only processes edges where both endpoints have already been node-enriched.
    Idempotent — skips edges already annotated with a 'why' field.
    Requires a configured LLM backend (set ANTHROPIC_API_KEY / GEMINI_API_KEY /
    OPENAI_API_KEY / OLLAMA_MODEL).

    Example: rme enrich-edges --kind CALLS --limit 100
    """
    root = Path.cwd()
    config = RmeConfig.detect(root)

    if not config.llm_backend:
        click.echo("No LLM backend configured. Set ANTHROPIC_API_KEY, GEMINI_API_KEY, "
                   "OPENAI_API_KEY, or OLLAMA_MODEL.")
        return

    db = Database(config.db_path)
    db.connect()

    from rme_graph.semantic.enricher import SemanticEnricher
    enricher = SemanticEnricher(db, config)
    count = enricher.enrich_edges(edge_kind=kind, limit=limit)
    db.close()

    click.echo(f"Enriched {count} {kind} edges with LLM annotations.")


@main.command()
@click.option('--format', 'fmt',
              type=click.Choice(['graphml', 'mermaid', 'neo4j', 'obsidian',
                                 'svg', 'canvas', 'all']),
              default='all', show_default=True,
              help="Export format. 'all' writes every format.")
@click.option('--output', default=None,
              help="Output path (file or directory). Defaults to project root.")
@click.option('--root', default=None,
              help="(Mermaid only) focus callflow on this function/class name.")
@click.option('--depth', default=3, show_default=True,
              help="(Mermaid only) hop depth for focused callflow.")
@click.option('--push', is_flag=True,
              help="(neo4j only) Push directly into a live Neo4j instead of a file.")
@click.option('--uri', default='bolt://localhost:7687', show_default=True,
              help="(neo4j --push) Bolt URI of the Neo4j instance.")
@click.option('--user', default='neo4j', show_default=True, help="(neo4j --push) username.")
@click.option('--password', default=None, help="(neo4j --push) password.")
def export(fmt, output, root, depth, push, uri, user, password):
    """Export the graph in multiple formats.

    \b
    graphml  — Standard XML format for Gephi, yEd, Cytoscape
    mermaid  — Flowchart diagram renderable in GitHub / GitLab / Notion
    neo4j    — Cypher CREATE statements for Neo4j import
    obsidian — One markdown note per node, wikilinked vault
    all      — Writes all four formats to the project root

    Examples:\n
      rme export --format graphml\n
      rme export --format mermaid --root process_payment --depth 4\n
      rme export --format neo4j --output ./neo4j_import.cypher\n
      rme export --format obsidian --output ./vault\n
      rme export --format all
    """
    from rme_graph.export.graphml  import export_graphml
    from rme_graph.export.mermaid  import export_mermaid
    from rme_graph.export.neo4j    import export_neo4j
    from rme_graph.export.obsidian import export_obsidian

    repo_root = Path.cwd()
    config = RmeConfig.detect(repo_root)
    db = Database(config.db_path)
    db.connect()

    out_base = Path(output) if output else repo_root

    def do_graphml():
        p = out_base if out_base.suffix == '.graphml' else out_base / 'graph.graphml'
        export_graphml(db, p)
        click.echo(f"GraphML  → {p}")

    def do_mermaid():
        p = out_base if out_base.suffix in ('.md', '.mmd') else out_base / 'callflow.md'
        export_mermaid(db, p, root_node_name=root, depth=depth)
        click.echo(f"Mermaid  → {p}")

    def do_neo4j():
        if push:
            from rme_graph.export.neo4j import push_neo4j
            try:
                res = push_neo4j(db, uri, user, password or "")
                click.echo(f"Neo4j    → pushed {res['statements']} statements to {uri}")
            except RuntimeError as exc:
                click.echo(f"Neo4j push failed: {exc}")
            return
        p = out_base if out_base.suffix in ('.cypher', '.cql') else out_base / 'graph.cypher'
        export_neo4j(db, p)
        click.echo(f"Neo4j    → {p}")

    def do_obsidian():
        p = out_base if not out_base.suffix else out_base / 'obsidian_vault'
        export_obsidian(db, p)
        click.echo(f"Obsidian → {p}/")

    def do_svg():
        from rme_graph.export.svg import export_svg
        p = out_base if out_base.suffix == '.svg' else out_base / 'graph.svg'
        export_svg(db, p)
        click.echo(f"SVG      → {p}")

    def do_canvas():
        from rme_graph.export.canvas import export_canvas
        p = out_base if out_base.suffix == '.canvas' else out_base / 'graph.canvas'
        export_canvas(db, p)
        click.echo(f"Canvas   → {p}")

    dispatch = {
        'graphml':  do_graphml,
        'mermaid':  do_mermaid,
        'neo4j':    do_neo4j,
        'obsidian': do_obsidian,
        'svg':      do_svg,
        'canvas':   do_canvas,
    }

    if fmt == 'all':
        for fn in dispatch.values():
            fn()
    else:
        dispatch[fmt]()

    db.close()


@main.command("god-nodes")
@click.option('--limit', default=10, show_default=True, help="Max nodes to return")
def god_nodes(limit):
    """List the most architecturally central nodes (god nodes).

    Ranked by betweenness centrality — the load-bearing abstractions with the
    widest blast radius. Falls back to degree ranking if clustering hasn't run.

    Example: rme god-nodes --limit 15
    """
    from rme_graph import analysis
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    rows = analysis.god_nodes(db, limit=limit)
    db.close()

    if not rows:
        click.echo("No god nodes found. Run 'rme index' or 'rme cluster' first.")
        return

    click.echo("God nodes (highest blast radius):\n")
    click.echo(f"  {'Betweenness':>11}  {'PageRank':>9}  {'Deg':>4}  Node")
    click.echo(f"  {'-'*11}  {'-'*9}  {'-'*4}  ----")
    for r in rows:
        click.echo(
            f"  {r.get('betweenness', 0.0):>11.4f}  {r.get('pagerank', 0.0):>9.4f}  "
            f"{r.get('degree', 0):>4}  {r['name']}  [{r['kind']}]"
        )


@main.command()
def stats():
    """Show summary statistics for the knowledge graph.

    Node/edge counts, languages, kind breakdowns, edge-confidence
    distribution, community count and god-node count.

    Example: rme stats
    """
    from rme_graph import analysis
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    s = analysis.graph_stats(db)
    db.close()

    click.echo("Graph statistics:\n")
    click.echo(f"  Nodes:        {s['total_nodes']}")
    click.echo(f"  Edges:        {s['total_edges']}")
    click.echo(f"  Files:        {s['files']}")
    click.echo(f"  Languages:    {', '.join(s['languages']) or '(none)'}")
    click.echo(f"  Communities:  {s['communities']}")
    click.echo(f"  God nodes:    {s['god_nodes']}")
    if s["nodes_by_kind"]:
        click.echo("\n  Node kinds:")
        for kind, n in s["nodes_by_kind"].items():
            click.echo(f"    {n:>6}  {kind}")
    if s["edges_by_kind"]:
        click.echo("\n  Edge kinds:")
        for kind, n in s["edges_by_kind"].items():
            click.echo(f"    {n:>6}  {kind}")
    if s["edge_confidence"]:
        click.echo("\n  Edge confidence:")
        for conf, n in s["edge_confidence"].items():
            click.echo(f"    {n:>6}  {conf}")


@main.command()
@click.argument('community_id', type=int)
def community(community_id):
    """List all nodes in a community (a tightly-coupled cluster).

    Community IDs come from 'rme cluster' / 'rme stats' output.

    Example: rme community 0
    """
    from rme_graph import analysis
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    members = analysis.community_members(db, community_id)
    db.close()

    if not members:
        click.echo(f"No nodes found in community {community_id}.")
        click.echo("Tip: run 'rme cluster' to compute communities.")
        return

    click.echo(f"Community {community_id} - {len(members)} members:\n")
    for m in members:
        flag = "  *god*" if m.get("is_god_node") else ""
        click.echo(f"  {m['file_path']}  [{m['kind']}]  {m['name']}{flag}")


@main.command()
@click.argument('node_id')
@click.option('--relation', default=None, help="Filter by edge kind (e.g. CALLS)")
@click.option('--direction', default='both',
              type=click.Choice(['out', 'in', 'both']), show_default=True)
def neighbors(node_id, relation, direction):
    """Show the direct (1-hop) neighbors of a node.

    Example: rme neighbors "python:src/auth.py:function:login" --relation CALLS
    """
    from rme_graph import analysis
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()

    # Accept either an exact node ID or a human name (resolve the latter).
    resolved = analysis.resolve_node(db, node_id)
    target_id = resolved["id"] if resolved else node_id

    result = analysis.neighbors(db, target_id, relation=relation, direction=direction)
    db.close()

    out, inc = result["outgoing"], result["incoming"]
    if not out and not inc:
        click.echo(f"No neighbors found for: {node_id}")
        return

    click.echo(f"Neighbors of {target_id}:")
    if out:
        click.echo(f"\n  Outgoing ({len(out)}):")
        for e in out:
            click.echo(f"    --[{e['kind']}]--> {e['name'] or e['id']}  ({e['confidence']})")
    if inc:
        click.echo(f"\n  Incoming ({len(inc)}):")
        for e in inc:
            click.echo(f"    <--[{e['kind']}]-- {e['name'] or e['id']}  ({e['confidence']})")


@main.command()
@click.argument('source')
@click.argument('target')
@click.option('--max-hops', default=8, show_default=True, help="Max hops to search")
def path(source, target, max_hops):
    """Find the shortest relationship chain between two concepts.

    Resolves SOURCE and TARGET by name (or node ID) and shows each hop with
    its relation kind — answers "how does X reach Y?".

    Example: rme path process_payment DatabasePool
    """
    from rme_graph import analysis
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    result = analysis.shortest_path(db, source, target, max_hops=max_hops)

    if "error" in result and not result.get("path"):
        click.echo(result["error"])
        db.close()
        return

    src_name = result["source"]["name"]
    tgt_name = result["target"]["name"]
    click.echo(f"Shortest path ({result['hops']} hops): {src_name} -> {tgt_name}\n")
    chain = src_name
    for step in result["path"]:
        arrow = "--" if step["direction"] == "->" else "<-"
        to_node = db.execute("SELECT name FROM nodes WHERE id = ?", (step["to"],)).fetchone()
        to_name = to_node["name"] if to_node else step["to"]
        chain += f" {arrow}[{step['kind']}]{arrow} {to_name}"
    click.echo(f"  {chain}")
    db.close()


@main.command()
@click.option('--platform', default='claude', show_default=True,
              type=click.Choice(['claude', 'cursor', 'windsurf', 'gemini',
                                  'codex', 'agents', 'all']),
              help="Which agent/IDE to install instructions for.")
@click.option('--global', 'global_scope', is_flag=True,
              help="(claude only) Install to ~/.claude instead of this project.")
def install(platform, global_scope):
    """Install RME usage instructions into AI coding agents.

    Writes always-on guidance so agents prefer the RME graph over raw grep,
    and (for Claude) adds a PreToolUse reminder hook. Idempotent and safe to
    re-run — instruction blocks are replaced in place, JSON is merged.

    Examples:\n
      rme install                      # Claude (project)\n
      rme install --platform cursor\n
      rme install --platform all\n
      rme install --global             # Claude, user-wide
    """
    from rme_graph import install as installer
    root = Path.cwd()
    try:
        results = installer.install(platform, root, global_scope=global_scope)
    except ValueError as exc:
        click.echo(f"Error: {exc}")
        return
    for line in results:
        click.echo(f"  {line}")
    click.echo("\nRME instructions installed. Run 'rme init && rme index' if you "
               "haven't built the graph yet.")


@main.command()
def uninstall():
    """Remove RME instruction blocks and hooks from this project's agent files."""
    from rme_graph import install as installer
    root = Path.cwd()
    for line in installer.uninstall(root):
        click.echo(f"  {line}")


@main.command()
@click.argument('url')
def add(url):
    """Ingest an external URL (docs, RFC, design note) into the graph.

    Fetches the page, creates a document node, and links it to any code symbols
    it mentions. Only http/https are allowed; private/internal addresses are
    refused (SSRF protection).

    Example: rme add https://example.com/architecture.html
    """
    from rme_graph import ingest
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    try:
        result = ingest.add_url(db, url)
    except ingest.IngestError as exc:
        click.echo(f"Error: {exc}")
        db.close()
        return
    db.close()
    click.echo(f"Added document node {result['node_id']}")
    click.echo(f"  {result['chars']:,} chars, {result['references']} reference link(s) to code.")


@main.command()
@click.option('--kinds', default='concept', show_default=True,
              help="Comma-separated node kinds to dedup (default: concept only).")
@click.option('--threshold', default=0.85, show_default=True,
              help="Name similarity threshold (0-1) for merging.")
def dedup(kinds, threshold):
    """Merge near-duplicate nodes (default: LLM concept nodes only).

    Collapses entries like 'User Auth' / 'user_auth' / 'Authentication' into one,
    repointing their edges. Code symbols are left untouched by default — merging
    them would be unsafe.

    Example: rme dedup --threshold 0.9
    """
    from rme_graph import dedup as dd
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    kind_tuple = tuple(k.strip() for k in kinds.split(",") if k.strip())
    result = dd.dedup(db, kinds=kind_tuple, threshold=threshold)
    db.close()
    click.echo(f"Scanned {result['scanned']} node(s); merged {result['groups']} "
               f"group(s), removed {result['removed']} duplicate(s).")


@main.command()
def cost():
    """Show LLM token usage recorded during enrichment (.rme/cost.json)."""
    import json as _json
    root = Path.cwd()
    config = RmeConfig.detect(root)
    cost_path = config.db_path.parent / "cost.json"
    if not cost_path.exists():
        click.echo("No cost data yet. Run 'rme index' with an LLM backend configured.")
        return
    try:
        data = _json.loads(cost_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        click.echo(f"Could not read {cost_path}: {exc}")
        return
    totals = data.get("totals", {})
    click.echo("LLM token usage:\n")
    click.echo(f"  Calls:         {totals.get('calls', 0):,}")
    click.echo(f"  Input tokens:  {totals.get('input_tokens', 0):,}")
    click.echo(f"  Output tokens: {totals.get('output_tokens', 0):,}")


@main.command()
@click.option('--question', '-q', 'questions', multiple=True,
              help="Question to benchmark (repeatable). Uses defaults if omitted.")
def benchmark(questions):
    """Measure how many tokens RME saves vs. grepping and reading the hits.

    Reports a per-question and overall reduction ratio — e.g. "37.0x" means a
    grep-and-read workflow would consume 37x the tokens of an `rme query`.

    Example: rme benchmark -q "authentication" -q "database pool"
    """
    from rme_graph import benchmark as bench
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    result = bench.run_benchmark(db, list(questions) or None)
    db.close()

    click.echo("Token-reduction benchmark (honest methodology):")
    click.echo(f"  baseline = grep output + full source of every matching file")
    click.echo(f"  rme      = pointer list + the top "
               f"{result['reads_charged_per_question']} node bodies the agent then reads\n")
    click.echo(f"  {'Reduction':>9}  {'rme':>7}  {'grep':>9}  Question")
    click.echo(f"  {'-'*9}  {'-'*7}  {'-'*9}  --------")
    for r in result["per_question"]:
        click.echo(
            f"  {str(r['reduction']) + 'x':>9}  {r['rme_tokens']:>7}  "
            f"{r['grep_tokens']:>9}  {r['question']}"
        )
    click.echo(
        f"\n  Overall: {result['overall_reduction']}x fewer tokens "
        f"({result['total_rme_tokens']:,} vs {result['total_grep_tokens']:,})."
    )
    click.echo(f"  Avg saved per question: ~{result['avg_tokens_saved_per_question']:,} tokens.")
    bc = result["build_cost"]
    if bc["enrichment_calls"]:
        click.echo(
            f"\n  One-time build cost: structural 0 tokens (tree-sitter); enrichment "
            f"{bc['enrichment_input_tokens']:,} in / {bc['enrichment_output_tokens']:,} out "
            f"across {bc['enrichment_calls']} call(s)."
        )
        if result["break_even_questions"]:
            click.echo(f"  Break-even vs grep baseline: ~{result['break_even_questions']} questions.")
    else:
        click.echo("\n  One-time build cost: 0 tokens (structural only, no enrichment run).")


@main.command()
@click.option('--triage', is_flag=True,
              help="Sort by urgency (CI-FAIL, CHANGES-REQ, ... APPROVED).")
@click.option('--base', default=None, help="Flag PRs not targeting this base branch.")
def prs(triage, base):
    """List open GitHub PRs with graph-aware blast radius and triage status.

    Requires the GitHub CLI (`gh`) to be installed and authenticated. For each
    PR, shows how many graph nodes and communities its changed files touch.

    Example: rme prs --triage --base main
    """
    from rme_graph import pr as prmod
    root = Path.cwd()
    config = RmeConfig.detect(root)
    db = Database(config.db_path)
    db.connect()
    try:
        raw = prmod.fetch_prs(root)
    except RuntimeError as exc:
        click.echo(f"Error: {exc}")
        db.close()
        return
    rows = prmod.enrich_prs(db, raw, base=base, triage=triage)
    db.close()

    if not rows:
        click.echo("No open pull requests.")
        return

    click.echo(f"Open pull requests ({len(rows)}):\n")
    click.echo(f"  {'#':>5}  {'Status':<11}  {'Age':>4}  {'Files':>5}  {'Nodes':>5}  {'Comm':>4}  Title")
    click.echo(f"  {'-'*5}  {'-'*11}  {'-'*4}  {'-'*5}  {'-'*5}  {'-'*4}  -----")
    for p in rows:
        age = f"{p['days_old']}d"
        title = (p["title"][:50] + "...") if len(p["title"]) > 53 else p["title"]
        click.echo(
            f"  {p['number']:>5}  {p['status']:<11}  {age:>4}  {p['files_changed']:>5}  "
            f"{p['nodes_affected']:>5}  {len(p['communities']):>4}  {title}"
        )


@main.group()
def hook():
    """Manage the git hooks that keep the graph fresh on commit."""
    pass


@hook.command("install")
def hook_install():
    """Install post-commit / post-checkout hooks for auto incremental indexing.

    After every commit or branch switch, the graph updates in the background
    via 'rme index --incremental'. Idempotent and safe to re-run.
    """
    from rme_graph import hooks
    root = Path.cwd()
    try:
        results = hooks.install(root)
    except RuntimeError as exc:
        click.echo(f"Error: {exc}")
        return
    for line in results:
        click.echo(f"  {line}")
    click.echo("\nGit hooks installed. The graph will refresh after each commit.")


@hook.command("uninstall")
def hook_uninstall():
    """Remove the rme git hooks (preserves any other hook content)."""
    from rme_graph import hooks
    for line in hooks.uninstall(Path.cwd()):
        click.echo(f"  {line}")


@hook.command("status")
def hook_status():
    """Show whether the rme git hooks are installed."""
    from rme_graph import hooks
    for name, installed in hooks.status(Path.cwd()).items():
        mark = "installed" if installed else "not installed"
        click.echo(f"  {name:<14} {mark}")


@main.command()
@click.argument("repo", default=".", type=click.Path(exists=True))
def vacuum(repo):
    """Reclaim storage: VACUUM + WAL checkpoint on the RME database.

    Run this after a large initial index or after deleting many files.
    Typical savings: 30-50% on the co_change_scores table after the
    mega-commit guard removes historic bloat.

    Example: rme vacuum
    """
    root = Path(repo).resolve()
    config = RmeConfig.detect(root)
    if not config.db_path.exists():
        click.echo("No .rme/memory.db found. Run 'rme index' first.")
        return
    db = Database(config.db_path)
    db.connect()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.commit()
    db.execute("VACUUM")
    db.commit()
    db.close()
    click.echo("Database vacuumed and WAL truncated.")


if __name__ == '__main__':
    main()
