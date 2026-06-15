"""Dependency-manifest extractor: package.json, pyproject.toml, requirements.txt.

Turns declared dependencies into graph nodes so agents can ask "what uses
fastapi?" or see third-party surface area in stats. The design rule that
keeps this from becoming node confetti (graphify's 23%-isolated-nodes
problem): every dependency node is created WITH a DEPENDS_ON edge from its
manifest file node — a dependency can never enter the graph disconnected.

Dependency node IDs are shared across manifests (``dep:fastapi``), so a
monorepo with three package.json files converges on one node per package
with three inbound edges — exactly the shape an impact query wants.
"""

import json
import re
from pathlib import Path
from typing import List, Tuple

from rme_graph.extraction.languages.base import (
    LanguageExtractor, ExtractedNode, ExtractedEdge,
)

# requirements.txt line: name[extras]==version  /  name>=1.0  /  bare name.
_REQ_LINE_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
# Poetry/PEP 621 dependency strings: "fastapi>=0.100", "uvicorn[standard]==0.23".
_PEP_DEP_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")

_MANIFEST_NAMES = {"package.json", "pyproject.toml", "requirements.txt",
                   "requirements-dev.txt", "requirements_dev.txt"}


def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-")


class ConfigDepsExtractor(LanguageExtractor):
    """Parses dependency manifests into file + dependency nodes."""

    @property
    def language(self) -> str:
        return "config"

    @property
    def extensions(self) -> List[str]:
        # Registered by exact filename via `handles`, but the coordinator
        # routes on suffix — .json/.toml/.txt are too broad, so the extract()
        # method itself rejects non-manifest files as its first check.
        return [".json", ".toml", ".txt"]

    @staticmethod
    def handles(file_path: Path) -> bool:
        return file_path.name.lower() in _MANIFEST_NAMES

    def extract(self, file_path: Path, source: bytes) -> Tuple[List[ExtractedNode], List[ExtractedEdge]]:
        if not self.handles(file_path):
            return [], []
        try:
            text = source.decode("utf-8")
        except UnicodeDecodeError:
            return [], []

        rel = file_path.as_posix()
        name = file_path.name.lower()
        deps: List[str] = []

        if name == "package.json":
            deps = self._parse_package_json(text)
        elif name == "pyproject.toml":
            deps = self._parse_pyproject(text)
        else:  # requirements*.txt
            deps = self._parse_requirements(text)

        if not deps:
            return [], []

        nodes: List[ExtractedNode] = []
        edges: List[ExtractedEdge] = []

        file_id = f"config:{rel}:file"
        nodes.append(ExtractedNode(
            node_id=file_id, kind="file", name=file_path.name,
            file_path=rel, language="config",
            line_start=1, line_end=text.count("\n") + 1,
            raw_source=text[:5000],
            metadata={"dependency_count": len(deps)},
        ))

        for dep in deps:
            dep_id = f"dep:{dep}"
            nodes.append(ExtractedNode(
                node_id=dep_id, kind="dependency", name=dep,
                file_path=rel, language="external",
                line_start=0, line_end=0, raw_source="",
                metadata={"ecosystem": "npm" if name == "package.json" else "pypi"},
            ))
            # The edge is created together with the node — a dependency can
            # never exist in the graph without at least this connection.
            edges.append(ExtractedEdge(
                source_id=file_id, target_id=dep_id,
                kind="DEPENDS_ON", confidence="EXTRACTED",
            ))

        return nodes, edges

    # ------------------------------------------------------------------

    @staticmethod
    def _parse_package_json(text: str) -> List[str]:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        if not isinstance(data, dict):
            return []
        deps: List[str] = []
        for key in ("dependencies", "devDependencies", "peerDependencies"):
            section = data.get(key)
            if isinstance(section, dict):
                deps.extend(_norm(k) for k in section if isinstance(k, str))
        return sorted(set(d for d in deps if d))

    @staticmethod
    def _parse_pyproject(text: str) -> List[str]:
        # tomllib is stdlib from 3.11; degrade to a regex scan below it or on
        # parse errors rather than failing the whole file.
        deps: List[str] = []
        try:
            import tomllib
            data = tomllib.loads(text)
            project = data.get("project", {})
            for spec in project.get("dependencies", []) or []:
                m = _PEP_DEP_RE.match(str(spec))
                if m:
                    deps.append(_norm(m.group(1)))
            for group in (project.get("optional-dependencies", {}) or {}).values():
                for spec in group or []:
                    m = _PEP_DEP_RE.match(str(spec))
                    if m:
                        deps.append(_norm(m.group(1)))
            poetry = data.get("tool", {}).get("poetry", {})
            for key in ("dependencies", "dev-dependencies"):
                section = poetry.get(key)
                if isinstance(section, dict):
                    deps.extend(_norm(k) for k in section
                                if isinstance(k, str) and k.lower() != "python")
        except Exception:
            for m in re.finditer(r'"([A-Za-z0-9][A-Za-z0-9._-]*)\s*[><=~!\[]', text):
                deps.append(_norm(m.group(1)))
        return sorted(set(d for d in deps if d))

    @staticmethod
    def _parse_requirements(text: str) -> List[str]:
        deps: List[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "-", "git+", "http")):
                continue
            m = _REQ_LINE_RE.match(line)
            if m:
                deps.append(_norm(m.group(1)))
        return sorted(set(d for d in deps if d))
