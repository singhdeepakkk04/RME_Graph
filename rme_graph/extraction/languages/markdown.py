import re
import json
from pathlib import Path
from typing import List, Tuple
from rme_graph.extraction.languages.base import LanguageExtractor, ExtractedNode, ExtractedEdge

class MarkdownExtractor(LanguageExtractor):
    @property
    def language(self) -> str:
        return "markdown"

    @property
    def extensions(self) -> List[str]:
        return [".md", ".mdx", ".txt"]

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        nodes = []
        edges = []
        
        try:
            text = source.decode("utf-8")
        except UnicodeDecodeError:
            return [], []

        rel_path = file_path.name

        # Backticked identifiers (`verify_token`, `AuthMiddleware`) are how
        # docs reference code. Stash them as pending_refs; the coordinator
        # resolves them to real nodes after all files are indexed and emits
        # `references` edges. Only identifier-shaped terms qualify — plain
        # words like `important` would create noise edges.
        ident_re = re.compile(r'`([A-Za-z_][A-Za-z0-9_.]{2,60})`')
        pending_refs = []
        seen_refs = set()
        for m in ident_re.finditer(text):
            term = m.group(1).split('.')[-1].split('(')[0]
            looks_like_code = ('_' in term or term[0].isupper()
                               or any(c.isupper() for c in term[1:]))
            if term and len(term) >= 3 and looks_like_code and term not in seen_refs:
                seen_refs.add(term)
                pending_refs.append(term)
                if len(pending_refs) >= 50:
                    break

        meta = {"full_length": len(text)}
        if pending_refs:
            meta["pending_refs"] = pending_refs

        # The file itself as a node
        doc_node = ExtractedNode(
            node_id=f"doc:{file_path.as_posix()}",
            kind="document",
            name=file_path.name,
            file_path=file_path.as_posix(),
            language="markdown",
            line_start=1,
            line_end=text.count("\n") + 1,
            raw_source=text[:5000], # store first 5k chars
            metadata=meta
        )
        nodes.append(doc_node)

        # Regex to find standard markdown links: [text](file.py) or [text](../path/to/file.ts)
        link_pattern = re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
        for match in link_pattern.finditer(text):
            link_text = match.group(1)
            link_target = match.group(2)

            # Basic heuristic: if it looks like a local file link (not http/s)
            if not link_target.startswith("http"):
                # We normalize the path somewhat heuristically
                # For an explicit link, we create a generic 'references' edge.
                # In the DB, target_id might match an actual file node later if the IDs align,
                # or it will just point to a virtual reference.
                target_id = f"file:{link_target}"
                
                edges.append(ExtractedEdge(
                    source_id=doc_node.id,
                    target_id=target_id,
                    kind="references",
                    metadata={"link_text": link_text}
                ))

        return nodes, edges
