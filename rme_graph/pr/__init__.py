"""GitHub pull-request triage with graph-aware blast radius.

`rme prs` lists open PRs and, for each, computes which parts of the graph the
changed files touch (impacted nodes + communities) plus a triage status, so a
maintainer can decide merge order at a glance.

The GitHub call is isolated in `fetch_prs` (shells out to the `gh` CLI). The
enrichment logic in `enrich_prs` is pure and unit-tested with canned data.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from rme_graph.storage.db import Database
from rme_graph.impact.traversal import ImpactScorer

# gh pr list field set we request.
_GH_FIELDS = "number,title,headRefName,baseRefName,isDraft,reviewDecision,statusCheckRollup,updatedAt,files"


def fetch_prs(repo_root, limit: int = 30) -> List[Dict[str, Any]]:
    """Fetch open PRs via the `gh` CLI. Raises RuntimeError if gh is unavailable."""
    try:
        out = subprocess.run(
            ["gh", "pr", "list", "--state", "open", "--limit", str(limit),
             "--json", _GH_FIELDS],
            cwd=repo_root, capture_output=True, text=True, check=True,
        )
    except FileNotFoundError:
        raise RuntimeError("GitHub CLI (gh) not found. Install it or run 'gh auth login'.")
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"gh pr list failed: {exc.stderr.strip() or exc}")
    try:
        return json.loads(out.stdout or "[]")
    except json.JSONDecodeError:
        return []


def _days_old(updated_at: Optional[str]) -> int:
    if not updated_at:
        return 0
    try:
        dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
    except ValueError:
        return 0
    return max(0, (datetime.now(timezone.utc) - dt).days)


def _ci_failed(rollup: Any) -> bool:
    """True if any check in gh's statusCheckRollup is a failure."""
    if not isinstance(rollup, list):
        return False
    for check in rollup:
        # CheckRun uses 'conclusion'; StatusContext uses 'state'.
        concl = str(check.get("conclusion", "")).upper()
        state = str(check.get("state", "")).upper()
        if concl in ("FAILURE", "TIMED_OUT", "CANCELLED") or state in ("FAILURE", "ERROR"):
            return True
    return False


def _classify(pr: Dict[str, Any], base: Optional[str], days_old: int) -> str:
    if base and pr.get("baseRefName") and pr["baseRefName"] != base:
        return "WRONG-BASE"
    if pr.get("isDraft"):
        return "DRAFT"
    if str(pr.get("reviewDecision", "")).upper() == "CHANGES_REQUESTED":
        return "CHANGES-REQ"
    if _ci_failed(pr.get("statusCheckRollup")):
        return "CI-FAIL"
    if str(pr.get("reviewDecision", "")).upper() == "APPROVED":
        return "APPROVED"
    if days_old > 14:
        return "STALE"
    return "PENDING"


# Lower number = more urgent (sorted first).
_STATUS_ORDER = {
    "CI-FAIL": 0, "CHANGES-REQ": 1, "WRONG-BASE": 2,
    "STALE": 3, "PENDING": 4, "DRAFT": 5, "APPROVED": 6,
}


def _pr_files(pr: Dict[str, Any]) -> List[str]:
    files = pr.get("files") or []
    out = []
    for f in files:
        path = f.get("path") if isinstance(f, dict) else f
        if path:
            out.append(path)
    return out


def _graph_impact(db: Database, changed_files: List[str]) -> Dict[str, Any]:
    """Run impact analysis and collect affected node count + communities touched."""
    if not changed_files:
        return {"nodes_affected": 0, "communities": []}
    scorer = ImpactScorer(db)
    report = scorer.analyze_impact(changed_files)
    impacted_ids = [item["node_id"] for item in report.get("impacted", [])]

    communities: set = set()
    if impacted_ids:
        placeholders = ",".join("?" * len(impacted_ids))
        try:
            rows = db.execute(
                f"SELECT DISTINCT community_id FROM node_communities "
                f"WHERE node_id IN ({placeholders})",
                tuple(impacted_ids),
            ).fetchall()
            communities = {r["community_id"] for r in rows}
        except Exception:
            communities = set()

    return {"nodes_affected": len(impacted_ids), "communities": sorted(communities)}


def enrich_prs(db: Database, prs: List[Dict[str, Any]],
               base: Optional[str] = None, triage: bool = False) -> List[Dict[str, Any]]:
    """Annotate raw PR dicts with graph impact, status and age. Pure / testable."""
    enriched: List[Dict[str, Any]] = []
    for pr in prs:
        days_old = _days_old(pr.get("updatedAt"))
        status = _classify(pr, base, days_old)
        changed = _pr_files(pr)
        impact = _graph_impact(db, changed)
        enriched.append({
            "number": pr.get("number"),
            "title": pr.get("title", ""),
            "branch": pr.get("headRefName", ""),
            "base": pr.get("baseRefName", ""),
            "status": status,
            "days_old": days_old,
            "files_changed": len(changed),
            "nodes_affected": impact["nodes_affected"],
            "communities": impact["communities"],
        })

    if triage:
        enriched.sort(key=lambda p: (_STATUS_ORDER.get(p["status"], 9),
                                     -p["nodes_affected"]))
    else:
        enriched.sort(key=lambda p: -(p["number"] or 0))
    return enriched
