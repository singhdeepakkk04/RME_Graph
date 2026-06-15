import subprocess
import json
from pathlib import Path
from datetime import datetime, timezone
from rme_graph.storage.db import Database

# Commits touching more than this many files are almost always mass refactors /
# initial imports. Generating O(N²) pairs from them inflates the co_change_scores
# table by orders of magnitude and produces zero useful signal.
_MAX_FILES_PER_COMMIT = 50


class GitMiner:
    """Extracts git commit history and calculates historical co-change scores."""

    def __init__(self, repo_root: Path, db: Database, history_days: int = 365,
                 cochange_min_count: int = 1):
        self.repo_root = repo_root
        self.db = db
        self.history_days = history_days
        self.cochange_min_count = cochange_min_count

    def mine_commits(self):
        """Uses `git log` to extract commit history and updates `git_commits` table."""
        try:
            cmd = ['git', 'log', f'--since={self.history_days}.days', '--name-only', '--format=COMMIT|%H|%at|%an|%s']
            result = subprocess.run(cmd, cwd=self.repo_root, capture_output=True, text=True, check=True)
            output = result.stdout
        except subprocess.CalledProcessError:
            print("Git log failed. Is this a git repository?")
            return

        current_commit = None
        commits = []
        
        for line in output.splitlines():
            if line.startswith("COMMIT|"):
                if current_commit:
                    commits.append(current_commit)
                parts = line.split("|", 4)
                if len(parts) == 5:
                    dt = datetime.fromtimestamp(int(parts[2]), tz=timezone.utc).isoformat()
                    current_commit = {
                        "hash": parts[1], "committed_at": dt,
                        "author": parts[3], "message": parts[4],
                        "files_changed": []
                    }
            elif line.strip() and current_commit:
                current_commit["files_changed"].append(line.strip())

        if current_commit:
            commits.append(current_commit)

        for c in commits:
            if not c["files_changed"]: continue
            files_json = json.dumps(c["files_changed"])
            self.db.execute('''
                INSERT OR IGNORE INTO git_commits (hash, message, author, committed_at, files_changed)
                VALUES (?, ?, ?, ?, ?)
            ''', (c["hash"], c["message"], c["author"], c["committed_at"], files_json))
        
        self.db.commit()
        self._calculate_cochange(commits)

    def _calculate_cochange(self, commits: list):
        """Calculates time-decayed co-change scores with mega-commit guard."""
        scores = {}
        pair_counts: dict = {}  # raw commit-occurrence count per pair
        file_weights = {}

        now = datetime.now(timezone.utc)

        for c in commits:
            dt = datetime.fromisoformat(c["committed_at"])
            days_ago = (now - dt).days
            # Exponential decay: half-life of 180 days
            weight = 0.5 ** (days_ago / 180.0)

            files = c["files_changed"]
            if len(files) > _MAX_FILES_PER_COMMIT:
                continue  # skip mega-commits — pure noise, O(N²) pairs

            for f in files:
                file_weights[f] = file_weights.get(f, 0) + weight

            for i in range(len(files)):
                for j in range(i + 1, len(files)):
                    a, b = sorted([files[i], files[j]])
                    scores[(a, b)] = scores.get((a, b), 0) + weight
                    pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

        for (a, b), shared_weight in scores.items():
            if shared_weight < 0.1:
                continue
            # Require the pair to have co-changed in at least cochange_min_count commits.
            if pair_counts.get((a, b), 0) < self.cochange_min_count:
                continue

            score_a = shared_weight / file_weights[a] if file_weights[a] > 0 else 0
            score_b = shared_weight / file_weights[b] if file_weights[b] > 0 else 0
            max_cond_score = max(score_a, score_b)

            if max_cond_score >= 0.3:
                self.db.execute(
                    "INSERT OR REPLACE INTO co_change_scores "
                    "(file_a, file_b, raw_count, conditional_score) VALUES (?, ?, ?, ?)",
                    (a, b, pair_counts[(a, b)], max_cond_score),
                )

        self.db.commit()
