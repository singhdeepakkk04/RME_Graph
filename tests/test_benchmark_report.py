"""Tests for the token-reduction benchmark and report enrichments."""
from pathlib import Path

from rme_graph import benchmark as bench
from rme_graph.reports.generator import ReportGenerator


def _seed(db):
    big_source = "def authenticate(user):\n    " + "# session handling\n    " * 200 + "return True\n"
    db.upsert_node("py:auth.py:file", "file", "auth.py", "auth.py", "python",
                   1, 600, "h", big_source)
    db.upsert_node("py:auth.py:function:authenticate", "function", "authenticate",
                   "auth.py", "python", 1, 5, "h", "def authenticate(user): return True")
    db.upsert_node("py:orphan.py:function:dead", "function", "dead", "orphan.py",
                   "python", 1, 3, "h", "def dead(): pass")
    db.upsert_edge("py:auth.py:file", "py:auth.py:function:authenticate", "CONTAINS")
    # Edge to a node that does not exist -> dangling/unresolved external symbol.
    db.upsert_edge("py:auth.py:function:authenticate", "python:module:hashlib", "IMPORTS")
    db.commit()


# ── benchmark ─────────────────────────────────────────────────────────────────

def test_estimate_tokens_nonzero():
    assert bench.estimate_tokens("hello world") > 0
    assert bench.estimate_tokens("") == 0


def test_run_benchmark_reports_reduction(tmp_db):
    _seed(tmp_db)
    # Several more files matching the terms: grep must read ALL of them,
    # while rme reads only the top few pointed-at nodes. (On a one-file
    # corpus the honest methodology is a wash by design — rme is charged
    # for the bodies it reads, and there is only one body.)
    big = "def helper():\n    " + "# session handling stuff\n    " * 150 + "pass\n"
    for i in range(5):
        tmp_db.upsert_node(f"py:mod{i}.py:file", "file", f"mod{i}.py",
                           f"mod{i}.py", "python", 1, 400, "h", big)
    tmp_db.commit()
    result = bench.run_benchmark(tmp_db, ["authenticate session handling"])
    assert result["per_question"]
    row = result["per_question"][0]
    # Pointers are tiny relative to the grep haul...
    assert row["rme_pointer_tokens"] < row["grep_tokens"]
    # ...and even charged with its reads, rme beats reading every grep hit.
    assert row["grep_tokens"] > row["rme_tokens"]
    assert result["overall_reduction"] >= 1.0
    assert "build_cost" in result


def test_run_benchmark_natural_language_query_not_zero(tmp_db):
    """Regression: multi-word NL questions must return results (the old
    implicit-AND FTS bug made every such query come back empty -> 0x)."""
    _seed(tmp_db)
    result = bench.run_benchmark(
        tmp_db, ["how does authenticate and session handling work"])
    row = result["per_question"][0]
    assert row["results"] > 0
    assert row["rme_tokens"] > 0


def test_run_benchmark_default_questions(tmp_db):
    _seed(tmp_db)
    result = bench.run_benchmark(tmp_db)
    assert len(result["per_question"]) == len(bench._DEFAULT_QUESTIONS)


# ── report enrichments ────────────────────────────────────────────────────────

def test_report_has_corpus_health_and_gaps(tmp_db, tmp_path):
    _seed(tmp_db)
    out = tmp_path / "GRAPH_REPORT.md"
    ReportGenerator(tmp_db, repo_root=tmp_path).generate(out)
    text = out.read_text(encoding="utf-8")
    assert "## Corpus Health" in text
    assert "## Knowledge Gaps" in text
    # The orphan function is isolated; the external import is unresolved.
    assert "dead" in text
    assert "hashlib" in text


def test_report_freshness_section_from_meta(tmp_db, tmp_path):
    _seed(tmp_db)
    tmp_db.set_meta("built_at_commit", "abc1234")
    out = tmp_path / "GRAPH_REPORT.md"
    # tmp_path is not a git repo -> "current HEAD unknown" branch.
    ReportGenerator(tmp_db, repo_root=tmp_path).generate(out)
    text = out.read_text(encoding="utf-8")
    assert "## Graph Freshness" in text
    assert "abc1234" in text


def test_report_no_freshness_without_meta(tmp_db, tmp_path):
    _seed(tmp_db)
    out = tmp_path / "GRAPH_REPORT.md"
    ReportGenerator(tmp_db, repo_root=tmp_path).generate(out)
    text = out.read_text(encoding="utf-8")
    assert "## Graph Freshness" not in text


def test_meta_get_set_roundtrip(tmp_db):
    assert tmp_db.get_meta("built_at_commit") is None
    tmp_db.set_meta("built_at_commit", "deadbeef")
    assert tmp_db.get_meta("built_at_commit") == "deadbeef"
