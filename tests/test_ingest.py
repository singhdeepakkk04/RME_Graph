"""Tests for URL ingestion with SSRF protection."""
import socket
import pytest
from unittest.mock import MagicMock

from rme_graph import ingest


def _force_resolve(monkeypatch, ip):
    """Make socket.getaddrinfo return a fixed IP for any host."""
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda host, *a, **k: [(2, 1, 6, "", (ip, 0))],
    )


# ── SSRF guard ────────────────────────────────────────────────────────────────

def test_rejects_non_http_scheme():
    with pytest.raises(ingest.IngestError):
        ingest._assert_safe_url("file:///etc/passwd")
    with pytest.raises(ingest.IngestError):
        ingest._assert_safe_url("ftp://example.com/x")


def test_rejects_loopback(monkeypatch):
    _force_resolve(monkeypatch, "127.0.0.1")
    with pytest.raises(ingest.IngestError):
        ingest._assert_safe_url("http://localhost/")


def test_rejects_private_and_metadata(monkeypatch):
    for ip in ("10.0.0.5", "192.168.1.1", "169.254.169.254"):
        _force_resolve(monkeypatch, ip)
        with pytest.raises(ingest.IngestError):
            ingest._assert_safe_url(f"http://internal/")


def test_allows_public_address(monkeypatch):
    _force_resolve(monkeypatch, "93.184.216.34")  # example.com
    scheme, host = ingest._assert_safe_url("https://example.com/page")
    assert scheme == "https"
    assert host == "example.com"


# ── HTML -> text ──────────────────────────────────────────────────────────────

def test_html_to_text_strips_tags_and_scripts():
    html_doc = "<html><head><style>x{}</style></head><body><p>Hello &amp; bye</p>" \
               "<script>evil()</script></body></html>"
    text = ingest._html_to_text(html_doc)
    assert "Hello & bye" in text
    assert "evil" not in text
    assert "<p>" not in text


# ── add_url end to end (mocked fetch) ─────────────────────────────────────────

def test_add_url_creates_doc_and_links(tmp_db, monkeypatch):
    tmp_db.upsert_node("py:auth.py:function:authenticate", "function", "authenticate",
                       "auth.py", "python", 1, 5, "h", "def authenticate(): pass")
    tmp_db.commit()

    monkeypatch.setattr(ingest, "fetch_url",
                        lambda url, timeout=15: "See the authenticate function for details.")
    result = ingest.add_url(tmp_db, "https://example.com/doc")

    assert result["node_id"] == "url:https://example.com/doc"
    assert result["references"] == 1
    # Document node persisted.
    row = tmp_db.execute("SELECT kind FROM nodes WHERE id = ?",
                         (result["node_id"],)).fetchone()
    assert row["kind"] == "document"
    # REFERENCES edge to the mentioned function.
    edge = tmp_db.execute(
        "SELECT COUNT(*) FROM edges WHERE kind='REFERENCES' AND target_id=?",
        ("py:auth.py:function:authenticate",),
    ).fetchone()[0]
    assert edge == 1


# ── SSRF redirect TOCTOU fix ──────────────────────────────────────────────────

def test_fetch_url_blocks_redirect_to_private_ip(monkeypatch):
    """A redirect from a public URL to a link-local IP must be blocked before reading."""
    real_getaddrinfo = socket.getaddrinfo

    def patched_getaddrinfo(host, *args, **kwargs):
        if host == "example.com":
            return [(2, 1, 6, "", ("93.184.216.34", 0))]
        # Let literal IPs (like 169.254.169.254) resolve normally.
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr("socket.getaddrinfo", patched_getaddrinfo)

    def fake_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 302
        resp.headers = {"Location": "http://169.254.169.254/latest/meta-data"}
        return resp

    monkeypatch.setattr("requests.get", fake_get)
    with pytest.raises(ingest.IngestError, match="Redirect to unsafe URL blocked"):
        ingest.fetch_url("https://example.com/page")


def test_fetch_url_too_many_redirects_raises(monkeypatch):
    """Infinite redirect loops must not hang — IngestError after max_redirects."""
    _force_resolve(monkeypatch, "93.184.216.34")

    call_count = {"n": 0}

    def fake_get(url, **kwargs):
        call_count["n"] += 1
        resp = MagicMock()
        resp.status_code = 302
        resp.headers = {"Location": "https://example.com/loop"}
        return resp

    monkeypatch.setattr("requests.get", fake_get)
    with pytest.raises(ingest.IngestError, match="Too many redirects"):
        ingest.fetch_url("https://example.com/loop", max_redirects=3)
    assert call_count["n"] == 4  # initial + 3 hops


def test_add_url_no_false_substring_match(tmp_db, monkeypatch):
    tmp_db.upsert_node("py:m.py:function:auth", "function", "auth", "m.py", "python",
                       1, 5, "h", "def auth(): pass")
    tmp_db.commit()
    # "authorization" should NOT match the symbol "auth" (word boundary).
    monkeypatch.setattr(ingest, "fetch_url",
                        lambda url, timeout=15: "This page is about authorization policies.")
    result = ingest.add_url(tmp_db, "https://example.com/doc")
    assert result["references"] == 0
