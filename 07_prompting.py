"""Grounded generation via Groq.

Three differences from the lab's `07_prompting.py`:

**It never fails silently.** The lab returned the string "Missing OPENROUTER_API_KEY." as
if it were an answer, so a misconfigured deployment looked like a working one that had
nothing to say. A missing key raises.

**Structured output.** The model returns JSON, so the citations can be checked in code:
an id the model cites that was never shown is a hallucination signal, and free text would
have hidden it completely.

**The refusal happens before the model, not after.** If the best reranked score is below
the calibrated floor, retrieval has already failed, and telling a model to be careful with
irrelevant context is far less reliable than never sending it. This is also what stops the
bill growing on questions the corpus cannot answer.
"""
import json
import os
import time
from functools import lru_cache
from importlib import import_module

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

context_mod = import_module("06_retrieve_context")

load_dotenv()

GROQ_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "llama-3.1-8b-instant")

# Set by calibrate.py. A hard-coded value lives on the reranker's output scale, so a model
# swap or a library version that changes the activation turns this into "refuse everything"
# or "answer everything" - with no exception raised either way.
ABSTAIN_FLOOR = float(os.getenv("ABSTAIN_FLOOR", "0.7825"))

SYSTEM_PROMPT = (
    "You are a customer-support assistant that answers strictly from supplied sources.\n"
    "Rules:\n"
    "1. Use only the numbered sources. Never add outside knowledge.\n"
    "2. If the sources do not answer the question, set answerable to false and leave answer empty.\n"
    "3. Cite the source numbers you actually used in source_ids.\n"
    "4. Be concise and practical: give the steps or the condition, not an apology.\n"
    "5. If the question needs the customer's own account or live data, set answerable to false.\n"
    "Reply with JSON only, no prose and no code fences, matching this schema:\n"
    '{"answerable": bool, "answer": string, "source_ids": [int], '
    '"confidence": "high"|"medium"|"low"}'
)


def get_api_key():
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:  # Streamlit Cloud keeps secrets in st.secrets, not in a .env file
            import streamlit as st

            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            key = ""
    return key


@lru_cache(maxsize=1)
def get_client():
    key = get_api_key()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Locally: copy .env.example to .env and fill it in. "
            "On Streamlit Cloud: Settings -> Secrets.")
    return OpenAI(base_url=GROQ_BASE_URL, api_key=key)


def chat_json(messages, model=None, max_tokens=700, retries=3):
    """Groq enforces per-minute request and token limits; a 429 is routine, not an error."""
    last = None
    target_model = model or os.getenv("GROQ_MODEL", GROQ_MODEL)
    for attempt in range(retries):
        try:
            resp = get_client().chat.completions.create(
                model=target_model, messages=messages, temperature=0,
                max_tokens=max_tokens, response_format={"type": "json_object"})
            return json.loads(resp.choices[0].message.content), dict(
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens)
        except RateLimitError as e:
            last = e
            time.sleep(2 ** attempt)
            continue
        except Exception as e:
            last = e
            if "404" in str(e) or "does not exist" in str(e).lower() or "access" in str(e).lower():
                try:
                    models = [m.id for m in get_client().models.list().data if "whisper" not in m.id and "guard" not in m.id]
                    preferred = [m for m in models if "qwen" in m.lower() or "gpt-oss" in m.lower() or "llama" in m.lower()]
                    fallback = preferred[0] if preferred else (models[0] if models else None)
                    if fallback and fallback != target_model:
                        target_model = fallback
                        continue
                except Exception:
                    pass
            raise
    raise last


def answer_question(index, question, pkg=None):
    pkg = pkg or context_mod.build_context(index, question)

    if not pkg["sources"] or pkg["top_score"] < ABSTAIN_FLOOR:
        return dict(answerable=False, answer="", source_ids=[], bad_citations=[],
                    confidence="low", gated=True, usage=None, pkg=pkg)

    out, usage = chat_json([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": f"Question:\n{pkg['query']}\n\nSources:\n{pkg['context_text']}"},
    ])

    valid = {s["source_id"] for s in pkg["sources"]}
    cited = [int(i) for i in out.get("source_ids", []) if str(i).lstrip("-").isdigit()]
    return dict(answerable=bool(out.get("answerable", False)),
                answer=str(out.get("answer", "")).strip(),
                source_ids=[i for i in cited if i in valid],
                bad_citations=[i for i in cited if i not in valid],
                confidence=out.get("confidence", "low"),
                gated=False, usage=usage, pkg=pkg)
