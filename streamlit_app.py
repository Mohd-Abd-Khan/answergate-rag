"""AnswerGate RAG - the chat interface.

This is presentation only. It calls exactly one thing, `Assistant.ask()`, and renders what
comes back; retrieval, chunking, calibration and evaluation are untouched by anything in
this file.

Three things here are deliberate rather than decorative:

**Every corpus number is read from the live index.** The sidebar shows the document count,
chunk count and corpus fingerprint that `Assistant` actually loaded. Hard-coding them
produces a dashboard that keeps reporting yesterday's store after a rebuild, which is worse
than showing nothing.

**Diagnostics stay visible.** The rewritten standalone question, the retrieval score, the
cache status and the blocked-source count are rendered next to each answer. When a follow-up
returns something odd, what the system actually searched for is the first thing you need,
and a stale-looking answer has to be traceable to the cache rather than to retrieval.

**Errors never show internals.** Streamlit's default is to print the traceback into the
browser; `showErrorDetails` is off in config.toml and every call site catches its own
exception and renders a sanitised message, because file paths and library internals are not
something to hand to whoever is using a support bot.
"""
import _bootstrap  # noqa: F401  - swaps in pysqlite3 before chromadb loads

import base64
import html
import re
from importlib import import_module
from pathlib import Path

import streamlit as st

APP_NAME = "AnswerGate RAG"
APP_TAGLINE = "Grounded answers for better customer support."
APP_DESCRIPTION = (
    "Ask questions about orders, payments, delivery, refunds, "
    "subscriptions, invoices, and customer accounts."
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SESSION = "streamlit"

STARTER_QUESTIONS = [
    "How do I cancel an order I just placed?",
    "What payment methods can I use?",
    "How long does delivery usually take?",
    "How do I get a refund for a returned item?",
]

def _configure_page(icon):
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=icon,
        layout="centered",
        initial_sidebar_state="expanded",
        menu_items={"about": f"{APP_NAME} — {APP_TAGLINE}\n\n{APP_DESCRIPTION}"},
    )


# Streamlit's favicon handling for SVG files has varied across releases, and this is the
# first Streamlit call in the script - if it raised, the whole app would fail to start over
# a decoration. Fall back to an emoji rather than let that happen on Cloud.
_logo_file = ASSETS / "answergate_logo.svg"
try:
    _configure_page(str(_logo_file) if _logo_file.exists() else "💬")
except Exception:  # noqa: BLE001
    try:
        _configure_page("💬")
    except Exception:  # noqa: BLE001 - already configured; nothing left to do
        pass

assistant_mod = import_module("09_assistant")


# --------------------------------------------------------------------------- assets
@st.cache_data(show_spinner=False)
def _read_asset(path, _mtime):
    """Cached on (path, mtime): editing an asset invalidates it without a manual cache
    clear, while a deployed app still reads each file exactly once."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return ""


def load_asset(name):
    """Read a local asset. Missing assets degrade to empty - never to a crash."""
    path = ASSETS / name
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return ""
    return _read_asset(str(path), mtime)


def inject_styles():
    css = load_asset("styles.css")
    if css:
        st.html(f"<style>{css}</style>")


def logo_data_uri():
    """The logo as an inline data URI.

    `st.html` sanitises its input and drops raw <svg> elements, so embedding the markup
    directly renders nothing. A base64 data URI on an <img> survives sanitisation and is
    still entirely local - no CDN, no remote host, nothing to be blocked or to leak a
    referrer.
    """
    svg = load_asset("answergate_logo.svg")
    if not svg:
        return ""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def logo_img(css_class):
    uri = logo_data_uri()
    if not uri:
        return ""
    return f'<img class="{css_class}" src="{uri}" alt="{esc(APP_NAME)} logo" />'


# --------------------------------------------------------------------------- safety
_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\"]+|(?:/[\w.\-]+){2,}")


def safe_message(exc, fallback="Something went wrong."):
    """A short, path-free description of a failure.

    Operational messages the pipeline raises on purpose ("The vector store is empty. Run:
    ...") are genuinely useful to whoever is running the app, so they are kept - but any
    filesystem path inside them is stripped first, and anything unrecognised collapses to a
    generic sentence rather than leaking a library traceback.
    """
    text = " ".join(str(exc).split())
    if not text:
        return fallback
    text = _PATH_RE.sub("…", text)
    if len(text) > 240:
        text = text[:237].rstrip() + "…"
    return text


def esc(value):
    return html.escape(str(value), quote=True)


# --------------------------------------------------------------------------- assistant
@st.cache_resource(show_spinner=False)
def load_assistant():
    return assistant_mod.Assistant()


def corpus_overview(index):
    """Documents, topics and categories, derived from whatever is actually indexed."""
    documents, categories = {}, set()
    for chunk in index.chunks:
        did = chunk.get("parent_document_id", chunk.get("document_id"))
        title = chunk.get("title", "")
        if did is not None and did not in documents:
            documents[did] = title
        category = chunk.get("category")
        if category:
            categories.add(str(category))
    titles = sorted(t for t in documents.values() if t)
    return dict(document_count=len(documents), chunk_count=len(index.chunks),
                titles=titles, categories=sorted(categories))


# --------------------------------------------------------------------------- rendering
def render_header():
    st.html(
        f"""
        <div class="ag-header">
          <div class="ag-header__logo">{logo_img("ag-header__mark")}</div>
          <div class="ag-header__text">
            <div class="ag-header__name">{esc(APP_NAME)}</div>
            <div class="ag-header__tagline">{esc(APP_TAGLINE)}</div>
          </div>
        </div>
        """
    )
    st.html(f'<div class="ag-subtitle">{esc(APP_DESCRIPTION)}</div>')


def render_welcome(overview):
    topics = "".join(f'<span class="ag-topic">{esc(t)}</span>' for t in overview["titles"][:14])
    more = len(overview["titles"]) - 14
    if more > 0:
        topics += f'<span class="ag-topic">+{more} more</span>'
    st.html(
        f"""
        <div class="ag-welcome">
          <div class="ag-welcome__title">Ask anything about your support documentation</div>
          <div class="ag-welcome__body">
            Answers are written only from the indexed documentation, with the exact sources
            shown underneath. If the answer is not in the documentation, this assistant says
            so instead of guessing.
          </div>
          <div class="ag-topics">{topics}</div>
        </div>
        """
    )


def render_suggestions():
    """Starter questions. Returns the clicked question, or None."""
    st.html('<div class="ag-eyebrow">Try one of these</div>')
    chosen = None
    for row in range(0, len(STARTER_QUESTIONS), 2):
        columns = st.columns(2, gap="small")
        for column, question in zip(columns, STARTER_QUESTIONS[row:row + 2]):
            with column:
                if st.button(question, key=f"starter_{row}_{question[:18]}",
                             use_container_width=True):
                    chosen = question
    return chosen


def diagnostic_pills(record):
    """The compact evidence strip under an answer."""
    pills = []
    if record.get("cached"):
        similarity = record.get("cache_similarity")
        label = "cached answer"
        if similarity is not None:
            label += f" · similarity {similarity}"
        pills.append(("cache", label))
    else:
        score = record.get("retrieval_score")
        if score is not None:
            pills.append(("good" if record.get("answered") else "warn",
                          f"retrieval {score}"))
        confidence = record.get("confidence")
        if confidence:
            pills.append(("", f"confidence {confidence}"))

    if record.get("gated"):
        pills.append(("warn", "below answer threshold"))
    if record.get("stale_blocked"):
        pills.append(("warn", f"{record['stale_blocked']} outdated source(s) blocked"))
    if record.get("bad_citations"):
        pills.append(("alert", f"invalid citations: {record['bad_citations']}"))
    if record.get("latency_ms") is not None:
        pills.append(("", f"{record['latency_ms']} ms"))

    spans = "".join(
        f'<span class="ag-pill{" ag-pill--" + kind if kind else ""}">{esc(text)}</span>'
        for kind, text in pills)
    return f'<div class="ag-pills">{spans}</div>'


def render_sources(sources, key_prefix):
    if not sources:
        return
    label = f"Sources ({len(sources)})"
    with st.expander(label, expanded=False):
        for position, source in enumerate(sources, start=1):
            title = source.get("title", "")
            section = source.get("section", "")
            heading = " · ".join(part for part in (f"Source {source.get('id', position)}",
                                                   title, section) if part)
            st.markdown(f"**{heading}**")
            meta_bits = []
            if source.get("score") is not None:
                meta_bits.append(f"relevance {source['score']}")
            if source.get("date"):
                meta_bits.append(f"effective {source['date']}")
            if meta_bits:
                st.html(f'<div class="ag-source-meta">{esc(" · ".join(meta_bits))}</div>')
            st.html(f'<div class="ag-source-text">{esc(source.get("chunk_text", ""))}</div>')
            if position < len(sources):
                st.divider()


def render_assistant_record(record, index, is_last):
    """One assistant turn: the answer, its evidence, its sources, its controls."""
    answered = record.get("answered", True)
    if answered:
        st.markdown(record.get("answer", ""))
    else:
        st.html(
            f"""
            <div class="ag-refusal">
              <div class="ag-refusal__label">Not in the documentation</div>
              {esc(record.get("answer", ""))}
            </div>
            """
        )

    standalone = record.get("standalone")
    question = record.get("question")
    if standalone and question and standalone != question:
        st.caption(f"Searched for: *{standalone}*")

    st.html(diagnostic_pills(record))
    render_sources(record.get("sources", []), f"msg{index}")

    # Cache invalidation stays available after the rerun that follows any click, which the
    # previous build lost - the control only existed on the freshly generated turn.
    if is_last and answered and record.get("standalone"):
        if st.button("Report an incorrect answer", key=f"report_{index}",
                     help="Removes this answer from the cache so it is regenerated next time."):
            try:
                st.session_state.assistant.forget_answer(record["standalone"])
                st.toast("Removed from the cache. It will be regenerated next time.")
            except Exception as exc:  # noqa: BLE001 - surfaced, never raised at the user
                st.toast(f"Could not clear the cache entry: {safe_message(exc)}")


# --------------------------------------------------------------------------- sidebar
def render_sidebar(assistant, overview):
    with st.sidebar:
        st.html(
            f"""
            <div class="ag-side-brand">
              {logo_img("ag-side-brand__mark")}
              <div class="ag-side-brand__name">{esc(APP_NAME)}</div>
            </div>
            """
        )

        st.subheader("Knowledge base")
        left, right = st.columns(2)
        left.metric("Documents", overview["document_count"])
        right.metric("Chunks", overview["chunk_count"])
        st.html(
            f"""
            <div class="ag-kv"><span>Corpus version</span>
              <code>{esc(assistant.index.version)}</code></div>
            <div class="ag-kv"><span>Categories</span>
              <span>{esc(len(overview["categories"]))}</span></div>
            """
        )
        if overview["titles"]:
            with st.expander("Topics covered"):
                for title in overview["titles"]:
                    st.write(f"- {title}")

        st.divider()
        st.subheader("Answer cache")
        try:
            stats = assistant.cache.stats()
        except Exception:  # noqa: BLE001
            stats = None

        if stats is None:
            st.caption("Cache statistics are unavailable.")
        else:
            left, right = st.columns(2)
            left.metric("Live", stats.get("live", 0))
            right.metric("Stale", stats.get("stale", 0))
            if stats.get("stale"):
                st.caption("Entries from an older corpus version. They are never served.")
                if st.button("Purge stale entries", use_container_width=True):
                    try:
                        removed = assistant.cache.purge_stale()
                        st.toast(f"Removed {removed} stale entr{'y' if removed == 1 else 'ies'}.")
                    except Exception as exc:  # noqa: BLE001
                        st.toast(f"Purge failed: {safe_message(exc)}")
                    st.rerun()

        use_cache = st.toggle(
            "Use answer cache", value=True,
            help="Repeated questions return the stored answer instead of calling the model, "
                 "so the same question always gets the same wording.")

        st.divider()
        st.subheader("Conversation")
        st.caption(f"{len(st.session_state.messages)} message(s) in this session.")
        if st.button("Clear conversation", use_container_width=True):
            assistant.reset_session(SESSION)
            st.session_state.messages = []
            st.rerun()

        st.html(
            '<div class="ag-foot">Answers are generated only from the indexed '
            'documentation. Retrieval diagnostics are shown with every reply.</div>'
        )
    return use_cache


# --------------------------------------------------------------------------- app
def main():
    inject_styles()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    render_header()

    with st.spinner("Loading the index and models…"):
        try:
            assistant = load_assistant()
        except Exception as exc:  # noqa: BLE001
            st.error(
                "**The assistant could not start.**\n\n"
                f"{safe_message(exc, 'The knowledge base could not be loaded.')}"
            )
            st.info(
                "If you are running this locally, build the store first:\n\n"
                "```\npython eval/generate_splits.py --force\n"
                "python 05_create_chroma_store.py --reset\n```"
            )
            st.stop()

    st.session_state.assistant = assistant
    overview = corpus_overview(assistant.index)
    use_cache = render_sidebar(assistant, overview)

    if not st.session_state.messages:
        render_welcome(overview)
        clicked = render_suggestions()
        if clicked:
            st.session_state.pending_question = clicked
            st.rerun()

    for position, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                render_assistant_record(
                    message, position,
                    is_last=(position == len(st.session_state.messages) - 1))

    typed = st.chat_input(f"Ask {APP_NAME} about orders, refunds, delivery…")
    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None

    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        result = None
        err_msg = None
        with st.spinner("Searching the documentation…"):
            try:
                result = assistant.ask(question, session_id=SESSION, use_cache=use_cache)
            except Exception as exc:  # noqa: BLE001
                err_msg = safe_message(exc, "The assistant is temporarily unavailable.")

        if result is None:
            st.error(
                "**That request could not be completed.**\n\n"
                f"{err_msg}"
            )
            st.session_state.messages.pop()
            st.stop()

        record = {
            "role": "assistant",
            "content": result["answer"],
            "answer": result["answer"],
            "question": result.get("question", question),
            "standalone": result.get("standalone"),
            "answered": result.get("answered", False),
            "cached": result.get("cached", False),
            "cache_similarity": result.get("cache_similarity"),
            "retrieval_score": result.get("retrieval_score"),
            "confidence": result.get("confidence"),
            "gated": result.get("gated", False),
            "stale_blocked": result.get("stale_blocked", 0),
            "bad_citations": result.get("bad_citations", []),
            "latency_ms": result.get("latency_ms"),
            "sources": result.get("sources", []),
        }
        render_assistant_record(record, len(st.session_state.messages), is_last=True)

    st.session_state.messages.append(record)
    st.rerun()


# Streamlit executes an app script with __name__ set to "__main__", so this guard does not
# change how the app runs - it only lets the UI tests import this module and exercise the
# helpers without rendering a page or loading the index.
if __name__ == "__main__":
    main()
