import warnings
warnings.filterwarnings("ignore")      # hides the Python 3.9 FutureWarning messages

import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from search import search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("google_genai").setLevel(logging.ERROR)
logger = logging.getLogger("paper_qa")      # our own messages show up in Render's Logs tab
load_dotenv(Path(__file__).parent / ".env")

VERBOSE = False        # set True to see progress messages when debugging
SHOW_SOURCES = True    # set False to print the answer only
MIN_SCORE = 0.35
NOT_FOUND = "I could not find this in the provided papers."

# Tried in order. Several different models, so one overloaded model (503) does not stop the app.
# If a name stops working, replace it with one from client.models.list().
MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(timeout=30000),   # 30 seconds, so a stuck model fails fast and the next one is tried
)

PROMPT = """You are a research assistant answering questions about a collection of arXiv papers.
Use ONLY the numbered excerpts below.
- Cite sources like [1] or [2] right after the claims they support.
- If the excerpts answer only part of the question, answer that part and say what is missing.
- Only if the excerpts contain nothing relevant, reply exactly: {not_found}
- Excerpts may mention other works in their text or reference lists. Do not present those as papers in this collection.
- Write plain text. Do not use LaTeX or dollar signs.
- Do not use outside knowledge.

Excerpts:
{context}

Question: {question}

Answer:"""

# Messages shown to the user for each kind of failure (details go to the logs only)
FAILURE_MESSAGES = {
    "quota": "The demo's AI usage limit has been reached. Please try again later.",
    "busy": "The AI service is busy right now. Please try again in a few minutes.",
}
DEFAULT_FAILURE = "The AI service is temporarily unavailable. Please try again later."


def log(msg):
    if VERBOSE:
        print(msg)


def get_text(resp):
    """Join only the text parts of the reply (avoids the 'non-text parts' warning)."""
    try:
        parts = resp.candidates[0].content.parts
        return "".join(p.text for p in parts if getattr(p, "text", None)).strip()
    except Exception:
        return (resp.text or "").strip()


def classify(msg):
    """Turn an error message into a simple category."""
    if any(c in msg for c in ("429", "RESOURCE_EXHAUSTED")):
        return "quota"        # rate limit or daily quota used up
    if any(c in msg for c in ("401", "403", "API_KEY", "PERMISSION_DENIED", "UNAUTHENTICATED")):
        return "key"          # missing, invalid or disabled API key
    if any(c in msg for c in ("404", "NOT_FOUND")):
        return "model"        # model name does not exist (any more)
    if any(c in msg for c in ("503", "504", "UNAVAILABLE", "DEADLINE")):
        return "busy"         # service overloaded or timed out
    return "other"


def call_llm(prompt):
    """Call the LLM with model fallback.

    Returns (text, None) on success, or (None, error_kind) if every model failed.
    The real error is always written to the logs.
    """
    last_kind = "other"
    for model_name in MODELS:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                text = get_text(resp)
                if text:
                    log(f"(answered by {model_name})")
                    return text, None
                logger.warning("Empty reply from model=%s attempt=%d", model_name, attempt + 1)
            except Exception as e:
                msg = str(e)
                last_kind = classify(msg)
                logger.warning(
                    "LLM call failed model=%s attempt=%d kind=%s: %s",
                    model_name, attempt + 1, last_kind, msg[:300],
                )
                if last_kind not in ("quota", "busy"):
                    break      # retrying will not help (bad key, wrong model name...): next model
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))   # short wait, then retry the same model
    logger.error("All models failed. Last error kind: %s", last_kind)
    return None, last_kind


def llm_text(prompt):
    """Plain LLM call used by nlp_tools.py. Returns text, or None if every model failed."""
    return call_llm(prompt)[0]


def answer(question, k=8):
    log("Searching papers...")
    hits = [h for h in search(question, k=k) if h["score"] >= MIN_SCORE]
    if not hits:
        return {"answer": NOT_FOUND, "sources": []}

    context = "\n\n".join(
        f'[{i}] ({h["title"]}, page {h["page"]}) {h["text"]}'
        for i, h in enumerate(hits, 1)
    )
    prompt = PROMPT.format(not_found=NOT_FOUND, context=context, question=question)

    log(f"Found {len(hits)} passages. Calling the LLM...")
    text, err = call_llm(prompt)

    if text is None:
        # LLM failed: still show the most relevant passages so the app stays useful
        note = FAILURE_MESSAGES.get(err, DEFAULT_FAILURE)
        passages = "\n\n".join(
            f'[{i}] {h["text"][:350]}...' for i, h in enumerate(hits[:3], 1)
        )
        return {
            "answer": f"{note}\n\nMost relevant passages from the papers:\n\n{passages}",
            "sources": hits,
        }

    if text.startswith(NOT_FOUND[:30]):   # refusal: show no sources
        return {"answer": NOT_FOUND, "sources": []}
    return {"answer": text, "sources": hits}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is retrieval augmented generation?"
    out = answer(q)
    print(f"\n{out['answer']}\n")
    if SHOW_SOURCES and out["sources"]:
        print("Sources:")
        for i, s in enumerate(out["sources"], 1):
            print(f'[{i}] {s["title"]} (page {s["page"]})')
