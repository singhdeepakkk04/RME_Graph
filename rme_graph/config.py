import os
import multiprocessing
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

@dataclass
class RmeConfig:
    repo_root: Path
    rme_dir: Path
    db_path: Path
    llm_backend: Optional[str]
    max_workers: int
    semantic_enabled: bool
    git_history_days: int
    cochange_min_count: int
    impact_depth: int
    hub_percentile: int

    @classmethod
    def detect(cls, repo_root: Path) -> "RmeConfig":
        """Auto-detects the RME workspace settings and environment variables."""
        rme_dir = repo_root / ".rme"
        db_path = rme_dir / "memory.db"
        
        # Detect LLM Backend from environment keys without importing huge SDKs.
        # RME_LLM_BACKEND forces a specific backend (including 'claude-cli',
        # which needs no API key); otherwise OLLAMA_MODEL takes priority as an
        # explicit local-inference opt-in.
        _KNOWN_BACKENDS = {"claude", "gemini", "openai", "groq", "kimi",
                           "deepseek", "ollama", "claude-cli"}
        llm_backend = None
        forced = os.environ.get("RME_LLM_BACKEND", "").strip().lower()
        if forced in _KNOWN_BACKENDS:
            llm_backend = forced
        elif os.environ.get("OLLAMA_MODEL"):
            llm_backend = "ollama"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            llm_backend = "claude"
        elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            llm_backend = "gemini"
        elif os.environ.get("OPENAI_API_KEY"):
            llm_backend = "openai"
        elif os.environ.get("GROQ_API_KEY"):
            llm_backend = "groq"
        elif os.environ.get("MOONSHOT_API_KEY"):
            llm_backend = "kimi"
        elif os.environ.get("DEEPSEEK_API_KEY"):
            llm_backend = "deepseek"
            
        try:
            max_workers = multiprocessing.cpu_count()
        except NotImplementedError:
            max_workers = 4

        return cls(
            repo_root=repo_root,
            rme_dir=rme_dir,
            db_path=db_path,
            llm_backend=llm_backend,
            max_workers=max_workers,
            semantic_enabled=True,
            git_history_days=365,
            cochange_min_count=3,
            impact_depth=3,
            hub_percentile=99
        )
