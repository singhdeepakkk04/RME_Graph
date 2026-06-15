import io
from pathlib import Path
from typing import List, Tuple
from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

class PDFExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return "pdf"

    @property
    def extensions(self) -> List[str]:
        return [".pdf"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        if PdfReader is None:
            return [], []

        nodes = []
        edges = []
        
        try:
            reader = PdfReader(io.BytesIO(source))
            pages = []
            for i in range(min(10, len(reader.pages))): # extract first 10 pages to avoid bloating DB
                pages.append(reader.pages[i].extract_text() or "")
            text = "\n".join(pages)
        except Exception:
            return [], []

        doc_node = ExtractedNode(
            node_id=f"doc:{file_path.as_posix()}",
            kind="document",
            name=file_path.name,
            file_path=file_path.as_posix(),
            language="pdf",
            line_start=1,
            line_end=len(reader.pages),
            raw_source=text[:5000],
            metadata={"pages": len(reader.pages), "full_length": len(text)}
        )
        nodes.append(doc_node)

        return nodes, edges
