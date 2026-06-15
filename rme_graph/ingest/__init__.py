"""External content ingestion (URLs) with SSRF protection.

`rme add <url>` fetches a web page, extracts its text, creates a `document`
node, and links it (REFERENCES) to any code symbols it mentions — so docs,
RFCs, and design notes become part of the queryable graph.

Security: only http/https are allowed, and the resolved host must not map to a
private/loopback/link-local/reserved address (blocks SSRF to cloud metadata
endpoints and internal services).
"""

from __future__ import annotations

import html
import ipaddress
import re
import socket
from typing import List, Tuple
from urllib.parse import urlparse, urljoin

import requests

from rme_graph.storage.db import Database

_MAX_BYTES = 5 * 1024 * 1024  # 5 MB cap on fetched content
_TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_ANY_TAG_RE = re.compile(r"<[^>]+>")


class IngestError(Exception):
    pass


def _assert_safe_url(url: str) -> Tuple[str, str]:
    """Validate scheme and that the host does not resolve to a private address."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise IngestError(f"Only http/https URLs are allowed (got {parsed.scheme!r}).")
    host = parsed.hostname
    if not host:
        raise IngestError("URL has no host.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise IngestError(f"Could not resolve host: {host}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            raise IngestError(f"Refusing to fetch private/reserved address ({ip}).")
    return parsed.scheme, host


def _html_to_text(content: str) -> str:
    content = _TAG_RE.sub(" ", content)
    content = _ANY_TAG_RE.sub(" ", content)
    content = html.unescape(content)
    return re.sub(r"\s+", " ", content).strip()


def fetch_url(url: str, timeout: int = 15, max_redirects: int = 5) -> str:
    """Fetch a URL safely and return plain text. Raises IngestError on failure.

    Redirects are followed manually: each hop's destination is validated against
    the SSRF guard *before* any bytes are read from it, closing the TOCTOU window
    in the old allow_redirects=True approach.
    """
    _assert_safe_url(url)
    current_url = url
    for _ in range(max_redirects + 1):
        try:
            resp = requests.get(current_url, timeout=timeout, stream=True,
                                allow_redirects=False,
                                headers={"User-Agent": "rme-ingest/1.0"})
        except requests.RequestException as exc:
            raise IngestError(f"Fetch failed: {exc}")

        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location", "").strip()
            if not location:
                raise IngestError("Redirect with no Location header.")
            next_url = urljoin(current_url, location)
            try:
                _assert_safe_url(next_url)
            except IngestError as exc:
                raise IngestError(
                    f"Redirect to unsafe URL blocked: {next_url!r}"
                ) from exc
            current_url = next_url
            continue

        resp.raise_for_status()
        raw = resp.raw.read(_MAX_BYTES, decode_content=True)
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        ctype = resp.headers.get("Content-Type", "")
        if "html" in ctype or "<html" in text[:2000].lower():
            text = _html_to_text(text)
        return text

    raise IngestError(f"Too many redirects for {url!r}")


def _link_references(db: Database, doc_id: str, text: str, max_links: int = 50) -> int:
    """Create REFERENCES edges from the doc to code symbols it mentions."""
    rows = db.execute(
        """SELECT DISTINCT name, id FROM nodes
           WHERE kind IN ('function', 'class', 'method', 'struct', 'interface')
             AND length(name) >= 4"""
    ).fetchall()
    lowered = text.lower()
    created = 0
    for r in rows:
        if created >= max_links:
            break
        # Word-boundary match to avoid spurious substring hits.
        if re.search(rf"\b{re.escape(r['name'].lower())}\b", lowered):
            db.execute(
                """INSERT INTO edges (source_id, target_id, kind, weight, confidence)
                   VALUES (?, ?, 'REFERENCES', 1.0, 'INFERRED')
                   ON CONFLICT(source_id, target_id, kind) DO NOTHING""",
                (doc_id, r["id"]),
            )
            created += 1
    return created


def add_url(db: Database, url: str) -> dict:
    """Ingest a URL into the graph as a document node. Returns a summary dict."""
    text = fetch_url(url)
    doc_id = f"url:{url}"
    title = url
    db.upsert_node(
        node_id=doc_id, kind="document", name=title, file_path=url,
        language="url", line_start=0, line_end=0,
        content_hash="", raw_source=text[:20000],
        metadata={"source_url": url},
    )
    links = _link_references(db, doc_id, text)
    db.commit()
    return {"node_id": doc_id, "chars": len(text), "references": links}
