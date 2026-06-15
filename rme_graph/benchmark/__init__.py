"""Token-reduction benchmark with an honest, end-to-end methodology.

What an agent actually does to answer a codebase question:

  BASELINE (no graph):  grep for the keywords -> read every matching file in
  full -> reason. Cost = grep output + the full source of all matching files.

  RME: `rme query` -> read ONLY the line ranges the pointers reference.
  Cost = the pointer list + the source of the top hits the agent would
  actually open (we charge the top ``_READS_PER_QUESTION`` node bodies, not
  zero — pointers alone don't answer questions, and pretending they do
  inflates the ratio dishonestly).

The report also amortizes one-time costs: structural indexing is free
(tree-sitter), and LLM enrichment cost is read from .rme/cost.json when
present, with a break-even question count vs. the baseline.
"""

from __future__ import annotations

import json
from typing import Dict, List

from rme_graph.storage.db import Database, tokenize_query

# How many of the returned pointers the agent is assumed to actually open.
_READS_PER_QUESTION = 3


def estimate_tokens(text: str) -> int:
    """Estimate token count. Uses tiktoken when available, else ~4 chars/token."""
    if not text:
        return 0
    try:
        import tiktoken  # type: ignore
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


# Mix of styles on purpose: keyword lookups AND natural-language questions.
# The NL ones are what agents actually send — a regression that breaks
# multi-word queries (like the old implicit-AND FTS bug) must show up here
# as a 0x, not stay hidden behind keyword-only defaults.
_DEFAULT_QUESTIONS = [
    "authentication",
    "how does authentication and session handling work",
    "database connection and queries",
    "where are errors handled",
    "configuration and settings",
    "what is the main entry point",
]


def _format_query_result(rows: List[Dict]) -> str:
    """Render search results the way an agent consumes them (compact pointers)."""
    lines = []
    for r in rows:
        span = (f"{r['line_start']}-{r['line_end']}"
                if r.get('line_end') else str(r.get('line_start', 0)))
        line = f"{r['file_path']}:{span}  [{r['kind']}]  {r['name']}"
        purpose = (r.get("purpose") or "").strip()
        if purpose:
            line += f"  - {purpose[:150]}"
        lines.append(line)
    return "\n".join(lines)


def _rme_read_tokens(db: Database, rows: List[Dict]) -> int:
    """Tokens for the node bodies the agent would open after seeing pointers."""
    total = 0
    for r in rows[:_READS_PER_QUESTION]:
        row = db.execute(
            "SELECT raw_source FROM nodes WHERE id = ?", (r["id"],)
        ).fetchone()
        if row:
            total += estimate_tokens(row["raw_source"] or "")
    return total


def _grep_tokens_for_terms(db: Database, terms: List[str]) -> Dict[str, int]:
    """Cost of the grep-and-read baseline for these terms.

    match_tokens approximates the grep output itself (every matching line);
    file_tokens is the full source of each distinct matching file — what the
    agent reads next, because grep gives line numbers but no understanding.
    """
    seen_files = set()
    file_tokens = 0
    match_tokens = 0
    for term in terms:
        pattern = f"%{term}%"
        rows = db.execute(
            """SELECT id, raw_source FROM nodes
               WHERE kind = 'file'
                 AND (raw_source LIKE ? OR name LIKE ?)""",
            (pattern, pattern),
        ).fetchall()
        term_l = term.lower()
        for r in rows:
            if r["id"] in seen_files:
                continue
            seen_files.add(r["id"])
            source = r["raw_source"] or ""
            file_tokens += estimate_tokens(source)
            matching_lines = [ln for ln in source.splitlines()
                              if term_l in ln.lower()]
            match_tokens += estimate_tokens("\n".join(matching_lines[:100]))
    return {"file_tokens": file_tokens, "match_tokens": match_tokens,
            "files": len(seen_files)}


def _enrichment_cost(db: Database) -> Dict:
    """Read one-time enrichment token spend from .rme/cost.json, if any."""
    try:
        cost_path = db.db_path.parent / "cost.json"
        if not cost_path.exists():
            return {"input_tokens": 0, "output_tokens": 0, "calls": 0}
        data = json.loads(cost_path.read_text(encoding="utf-8"))
        totals = data.get("totals", {})
        return {
            "input_tokens": int(totals.get("input_tokens", 0)),
            "output_tokens": int(totals.get("output_tokens", 0)),
            "calls": int(totals.get("calls", 0)),
        }
    except (OSError, ValueError, TypeError):
        return {"input_tokens": 0, "output_tokens": 0, "calls": 0}


def run_benchmark(db: Database, questions: List[str] | None = None,
                  limit: int = 15) -> Dict:
    """Run the token-reduction benchmark and return a structured result."""
    questions = questions or _DEFAULT_QUESTIONS
    per_question = []
    total_rme = 0
    total_grep = 0

    for q in questions:
        rows = db.search_nodes(q, limit=limit)
        pointer_tokens = estimate_tokens(_format_query_result(rows))
        read_tokens = _rme_read_tokens(db, rows)
        rme_tokens = pointer_tokens + read_tokens

        terms = tokenize_query(q)
        grep = _grep_tokens_for_terms(db, terms)
        grep_tokens = grep["file_tokens"] + grep["match_tokens"]

        ratio = (grep_tokens / rme_tokens) if rme_tokens else 0.0
        per_question.append({
            "question": q,
            "results": len(rows),
            "rme_tokens": rme_tokens,
            "rme_pointer_tokens": pointer_tokens,
            "rme_read_tokens": read_tokens,
            "grep_tokens": grep_tokens,
            "grep_files": grep["files"],
            "reduction": round(ratio, 1),
        })
        total_rme += rme_tokens
        total_grep += grep_tokens

    overall = (total_grep / total_rme) if total_rme else 0.0
    avg_saving = ((total_grep - total_rme) / len(questions)) if questions else 0

    enrich = _enrichment_cost(db)
    enrich_total = enrich["input_tokens"] + enrich["output_tokens"]
    break_even = (round(enrich_total / avg_saving, 1)
                  if avg_saving > 0 and enrich_total > 0 else 0.0)

    return {
        "per_question": per_question,
        "total_rme_tokens": total_rme,
        "total_grep_tokens": total_grep,
        "overall_reduction": round(overall, 1),
        "reads_charged_per_question": _READS_PER_QUESTION,
        "build_cost": {
            "structural_tokens": 0,  # tree-sitter, no LLM
            "enrichment_input_tokens": enrich["input_tokens"],
            "enrichment_output_tokens": enrich["output_tokens"],
            "enrichment_calls": enrich["calls"],
        },
        "avg_tokens_saved_per_question": int(avg_saving),
        "break_even_questions": break_even,
    }
