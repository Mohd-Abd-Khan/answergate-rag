"""Guards on the AnswerGate RAG interface.

These never call the LLM and never load the index. They import the app module - which is
safe because rendering lives behind a `__main__` guard - and otherwise read the source, the
stylesheet and the Streamlit config.

They exist because the UI failure modes that matter here are silent: a hard-coded chunk
count keeps reporting yesterday's corpus after a rebuild, a stray CDN link breaks the page
on a locked-down network, and a leaked traceback hands file paths to whoever is using the
support bot. None of those raise an exception.
"""
import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = ROOT / "streamlit_app.py"
CSS_PATH = ROOT / "assets" / "styles.css"
LOGO_PATH = ROOT / "assets" / "answergate_logo.svg"
CONFIG_PATH = ROOT / ".streamlit" / "config.toml"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP_SOURCE = APP_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def app():
    import streamlit_app

    return streamlit_app


# ----------------------------------------------------------------- branding
def test_branding_constants(app):
    assert app.APP_NAME == "AnswerGate RAG"
    assert app.APP_TAGLINE == "Grounded answers for better customer support."
    assert "orders" in app.APP_DESCRIPTION and "refunds" in app.APP_DESCRIPTION
    assert app.STARTER_QUESTIONS, "the empty state needs starter questions"


def test_assets_exist(app):
    assert CSS_PATH.exists(), "assets/styles.css is missing"
    assert LOGO_PATH.exists(), "assets/answergate_logo.svg is missing"
    assert CONFIG_PATH.exists(), ".streamlit/config.toml is missing"
    assert app.load_asset("styles.css").strip()
    assert app.load_asset("answergate_logo.svg").lstrip().startswith("<svg")


def test_missing_asset_degrades_instead_of_crashing(app):
    assert app.load_asset("definitely-not-here.css") == ""


def test_logo_is_an_inline_data_uri(app):
    uri = app.logo_data_uri()
    assert uri.startswith("data:image/svg+xml;base64,")
    assert "http" not in uri.split(",", 1)[0]
    assert app.logo_img("x").startswith("<img")


# ----------------------------------------------------------------- no remote resources
# `xmlns="http://www.w3.org/2000/svg"` is an XML namespace *identifier*. Browsers never
# fetch it, so it is not a remote resource - but every other http(s) reference would be.
_ALLOWED_URI = re.compile(r"https?://(?:localhost|127\.0\.0\.1|www\.w3\.org/)")


@pytest.mark.parametrize("path", [APP_PATH, CSS_PATH, LOGO_PATH])
def test_no_external_resources(path):
    """No CDN, no web font, no remote image - the app must work on a locked-down network."""
    text = path.read_text(encoding="utf-8")
    for match in re.finditer(r"https?://\S*", text):
        assert _ALLOWED_URI.match(match.group(0)), \
            f"{path.name} references a remote resource: {match.group(0)!r}"
    for pattern in (r"@import\s+url\(", r"fonts\.googleapis", r"cdn\.",
                    r"unpkg\.com", r"jsdelivr", r"<script"):
        found = re.search(pattern, text)
        assert not found, f"{path.name} pulls in remote code: {found.group(0)!r}"


def test_config_uses_only_builtin_fonts():
    config = CONFIG_PATH.read_text(encoding="utf-8")
    font = re.search(r'^font\s*=\s*"([^"]+)"', config, re.M)
    assert font, "no font declared"
    assert font.group(1) in {"sans serif", "serif", "monospace"}


def test_ui_makes_no_network_calls():
    tree = ast.parse(APP_SOURCE)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for banned in ("requests", "urllib", "httpx", "openai", "groq", "aiohttp", "socket"):
        assert banned not in imported, f"the UI imports {banned}"


# ----------------------------------------------------------------- corpus facts are dynamic
def test_no_hard_coded_corpus_facts():
    """Counts and fingerprints must come from the live index, never from a literal."""
    body = "\n".join(line for line in APP_SOURCE.splitlines()
                     if not line.strip().startswith("#"))
    assert not re.search(r"\b[0-9a-f]{16}\b", body), "a corpus fingerprint is hard-coded"
    for literal in ("432", "26872", "d4e8e694dafb7088"):
        assert literal not in body, f"{literal!r} is hard-coded in the UI"
    assert "index.version" in body, "the corpus version must be read from the index"


def test_corpus_overview_is_derived_from_the_index(app):
    class FakeIndex:
        chunks = [
            {"parent_document_id": "0", "document_id": "0", "title": "Cancel Order",
             "category": "order"},
            {"parent_document_id": "0", "document_id": "0", "title": "Cancel Order",
             "category": "order"},
            {"parent_document_id": "1", "document_id": "1", "title": "Get Refund",
             "category": "refund"},
        ]

    overview = app.corpus_overview(FakeIndex())
    assert overview["document_count"] == 2
    assert overview["chunk_count"] == 3
    assert overview["titles"] == ["Cancel Order", "Get Refund"]
    assert overview["categories"] == ["order", "refund"]


# ----------------------------------------------------------------- safety
def test_bootstrap_is_imported_before_anything_that_loads_chromadb():
    tree = ast.parse(APP_SOURCE)
    first = next(n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)))
    assert isinstance(first, ast.Import)
    assert first.names[0].name == "_bootstrap"


def test_safe_message_strips_paths(app):
    assert "C:" not in app.safe_message(Exception(r"boom at C:\Users\me\secret\app.py:12"))
    assert "/home" not in app.safe_message(Exception("boom at /home/me/secret/app.py"))
    assert app.safe_message(Exception("")) == "Something went wrong."
    assert len(app.safe_message(Exception("x" * 900))) <= 240


def test_safe_message_keeps_operational_guidance(app):
    text = app.safe_message(Exception("The vector store is empty. Run: python 05_x.py --reset"))
    assert "vector store is empty" in text


def test_html_is_escaped(app):
    assert app.esc("<script>alert(1)</script>") == \
        "&lt;script&gt;alert(1)&lt;/script&gt;"


def test_error_details_are_hidden_in_config():
    config = CONFIG_PATH.read_text(encoding="utf-8")
    assert re.search(r"^showErrorDetails\s*=\s*false", config, re.M), \
        "tracebacks would be rendered into the browser"


def test_no_absolute_local_paths_in_source():
    assert not re.search(r"[A-Za-z]:\\\\Users", APP_SOURCE)
    assert "__file__" in APP_SOURCE, "paths must be resolved relative to the app file"


# ----------------------------------------------------------------- preserved behaviour
def test_assistant_public_api_is_unchanged():
    """The UI is presentation only; the Assistant contract must not have moved."""
    tree = ast.parse((ROOT / "09_assistant.py").read_text(encoding="utf-8"))
    klass = next(n for n in ast.walk(tree)
                 if isinstance(n, ast.ClassDef) and n.name == "Assistant")
    methods = {f.name for f in klass.body if isinstance(f, ast.FunctionDef)}
    assert {"__init__", "ask", "session", "forget_answer", "reset_session"} <= methods

    ask = next(f for f in klass.body if isinstance(f, ast.FunctionDef) and f.name == "ask")
    assert [a.arg for a in ask.args.args] == ["self", "question", "session_id", "use_cache"]


@pytest.mark.parametrize("feature, needle", [
    ("conversation memory", "session_id=SESSION"),
    ("semantic cache toggle", "use_cache=use_cache"),
    ("cache statistics", "cache.stats()"),
    ("stale cache purge", "cache.purge_stale()"),
    ("cache invalidation", "forget_answer"),
    ("clear conversation", "reset_session"),
    ("source display", "render_sources"),
    ("chunk text shown", "chunk_text"),
    ("source relevance shown", "relevance"),
    ("standalone query display", "Searched for"),
    ("retrieval diagnostics", "retrieval_score"),
    ("cache similarity shown", "cache_similarity"),
    ("stale sources reported", "stale_blocked"),
    ("bad citations reported", "bad_citations"),
    ("latency reported", "latency_ms"),
    ("abstention surfaced", "gated"),
])
def test_ui_preserves_required_feature(feature, needle):
    assert needle in APP_SOURCE, f"the UI dropped: {feature}"


def test_every_ask_call_is_wrapped_in_error_handling():
    """A failure in ask() must render a message, never a traceback."""
    tree = ast.parse(APP_SOURCE)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "ask"]
    assert calls, "the UI never calls Assistant.ask"

    guarded = []
    for handler in (n for n in ast.walk(tree) if isinstance(n, ast.Try)):
        for node in ast.walk(handler):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "ask":
                guarded.append(node)
    assert len(guarded) == len(calls), "an Assistant.ask() call is not inside a try block"


def test_diagnostic_pills_cover_the_answer_record(app):
    record = dict(answered=True, cached=False, retrieval_score=0.87, confidence="high",
                  gated=False, stale_blocked=2, bad_citations=[7], latency_ms=910)
    html = app.diagnostic_pills(record)
    for expected in ("retrieval 0.87", "confidence high", "outdated source(s) blocked",
                     "invalid citations", "910 ms"):
        assert expected in html

    cached = app.diagnostic_pills(dict(answered=True, cached=True, cache_similarity=0.97))
    assert "cached answer" in cached and "similarity 0.97" in cached
