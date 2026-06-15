from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Tuple

class ExtractedNode:
    """Represents a node in the code graph (e.g., File, Function, Class)."""
    def __init__(self, node_id: str, kind: str, name: str, file_path: str,
                 language: str, line_start: int, line_end: int,
                 raw_source: str, metadata: Dict[str, Any] = None):
        self.id = node_id
        self.kind = kind
        self.name = name
        self.file_path = file_path
        self.language = language
        self.line_start = line_start
        self.line_end = line_end
        self.raw_source = raw_source
        self.metadata = metadata or {}

class ExtractedEdge:
    """Represents a relationship edge in the code graph (e.g., CALLS, IMPORTS)."""
    def __init__(self, source_id: str, target_id: str, kind: str,
                 weight: float = 1.0, metadata: Dict[str, Any] = None,
                 confidence: str = 'EXTRACTED'):
        self.source_id = source_id
        self.target_id = target_id
        self.kind = kind
        self.weight = weight
        self.metadata = metadata or {}
        # EXTRACTED = proven by AST, INFERRED = heuristic, AMBIGUOUS = semantic guess
        self.confidence = confidence

class LanguageExtractor(ABC):
    """Base interface for all tree-sitter language extractors."""
    
    @property
    @abstractmethod
    def language(self) -> str:
        """Returns the canonical language name (e.g., 'python', 'typescript')."""
        pass

    @property
    @abstractmethod
    def extensions(self) -> List[str]:
        """Returns the list of file extensions supported (e.g., ['.py', '.pyi'])."""
        pass

    @abstractmethod
    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        """Parses the source code and returns nodes and edges."""
        pass
