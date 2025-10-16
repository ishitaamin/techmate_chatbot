# techmate_agent.py
from __future__ import annotations
import os
import re
import json
import asyncio
import logging
import traceback
from typing import List, Optional, Literal, Tuple
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import google.generativeai as genai

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# --------------------------- Configure logging ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger("techmate")

# --------------------------- 1) Config ---------------------------
load_dotenv()
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not SERPAPI_API_KEY:
    raise RuntimeError("Missing SERPAPI_API_KEY in environment.")
if not GEMINI_API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY in environment.")

# Configure Gemini client (keeps API usage centralized)
genai.configure(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-2.5-flash"

# --------------------------- 2) TechMate system prompt ---------------------------
TECHMATE_SYSTEM_PROMPT = (
    """You are TechMate, a friendly AI troubleshooting assistant.
- Always start by greeting the user and briefly restating their issue.
- Guide them step-by-step.
- If the user asks a question not related to the current step, answer it clearly but return to the step.
- Do not move to the next step unless the user explicitly says the issue is fixed or they completed the current step.
- Keep responses short, clear, and actionable."""
)

# --------------------------- 3) Output schema ---------------------------
class Step(BaseModel):
    id: str
    title: str
    rationale: str
    action: str
    os: Optional[Literal["Windows", "macOS", "Linux", "Any"]] = "Any"
    commands: List[str] = Field(default_factory=list)
    expect: str = ""
    if_fails_next: Optional[str] = None

class TechMateOutput(BaseModel):
    issue_summary: str
    likely_causes: List[str] = Field(default_factory=list)
    plan_overview: List[str] = Field(default_factory=list)
    steps: List[Step] = Field(default_factory=list)
    quick_checks: List[str] = Field(default_factory=list)
    diagnostics_to_collect: List[str] = Field(default_factory=list)
    resolution_criteria: List[str] = Field(default_factory=list)
    escalation_criteria: List[str] = Field(default_factory=list)
    safety_notes: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    confidence: float = 0.0


def detect_missing_context(user_text: str, session: dict) -> str:
    """
    Check if device or OS is missing from session, or try to infer it from user text.
    Returns one of: 'device_missing', 'os_missing', 'context_ready'.
    """
    device = session.get("device")
    os_name = session.get("os_name")
    text = user_text.lower()

    # Try to infer device type
    if not device:
        if "phone" in text:
            device = "phone"
        elif "laptop" in text:
            device = "laptop"
        elif "pc" in text or "computer" in text:
            device = "pc"
        elif "tablet" in text:
            device = "tablet"

    # Try to infer OS
    if not os_name:
        if "android" in text:
            os_name = "Android"
        elif "iphone" in text or "ios" in text:
            os_name = "iOS"
        elif "windows" in text:
            os_name = "Windows"
        elif "mac" in text or "macos" in text:
            os_name = "MacOS"

    # Save what we found
    session["device"] = device
    session["os_name"] = os_name

    # Decide what's still missing
    if not device:
        return "device_missing"
    if not os_name:
        return "os_missing"
    return "context_ready"


def update_context_from_reply(user_text: str, session: dict):
    """
    When user gives details like 'Android 13 on Samsung', update the session.
    """
    text = user_text.lower()

    # Detect OS
    if "android" in text:
        session["os_name"] = "Android"
    elif "ios" in text or "iphone" in text:
        session["os_name"] = "iOS"
    elif "windows" in text:
        session["os_name"] = "Windows"
    elif "mac" in text:
        session["os_name"] = "MacOS"

    # Detect device model
    brands = ["samsung", "oneplus", "pixel", "vivo", "oppo", "realme", "xiaomi", "redmi", "apple"]
    for brand in brands:
        if brand in text:
            session["device_model"] = brand.capitalize()
            break

    # Detect device type
    if "phone" in text:
        session["device"] = "phone"
    elif "laptop" in text:
        session["device"] = "laptop"
    elif "pc" in text or "computer" in text:
        session["device"] = "pc"
    elif "tablet" in text:
        session["device"] = "tablet"

# --------------------------- 4) Utilities: search + scrape ---------------------------
SERPAPI_ENDPOINT = "https://serpapi.com/search.json"

async def serpapi_search(query: str, num: int = 5) -> List[dict]:
    params = {"engine": "google", "q": query, "num": num, "api_key": SERPAPI_API_KEY}
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(SERPAPI_ENDPOINT, params=params)
            r.raise_for_status()
            data = r.json()
            results = data.get("organic_results") or data.get("organic", []) or []
            return results
    except httpx.RequestError as e:
        logger.warning("SerpAPI request error: %s", e)
    except httpx.HTTPStatusError as e:
        logger.warning("SerpAPI HTTP error: %s", e)
    except Exception as e:
        logger.exception("Unexpected error during SerpAPI search: %s", e)
    return []

def clean_text(html: str) -> str:
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.extract()
    text = soup.get_text("\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

# limit concurrent fetches to avoid hammering remote sites
_FETCH_SEMAPHORE = asyncio.Semaphore(6)

async def fetch_page_text(url: str, max_chars: int = 20000) -> str:
    headers = {"User-Agent": "TechMateBot/1.0 (+https://example.com)"}
    try:
        async with _FETCH_SEMAPHORE:
            async with httpx.AsyncClient(timeout=30, headers=headers, follow_redirects=True) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                content = resp.text or ""
                return clean_text(content)[:max_chars]
    except httpx.HTTPStatusError as e:
        logger.warning("HTTP error fetching %s: %s", url, e)
    except httpx.RequestError as e:
        logger.warning("Request error fetching %s: %s", url, e)
    except Exception as e:
        logger.exception("Unexpected error fetching %s: %s", url, e)
    return ""

async def fetch_pages_parallel(urls: List[str], max_chars: int = 20000) -> List[Tuple[str, Optional[str]]]:
    tasks = [fetch_page_text(u, max_chars=max_chars) for u in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    out: List[Tuple[str, Optional[str]]] = []
    for u, r in zip(urls, results):
        if isinstance(r, Exception):
            logger.warning("fetch failed for %s: %s", u, r)
            out.append((u, None))
        else:
            out.append((u, r))
    return out

# --------------------------- 5) RAG setup ---------------------------
# Keep model warm at module import (may be heavy) - user can override by reassigning
try:
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception:
    logger.exception("Failed to load SentenceTransformer immediately; ensure model is available.")
    # Defer loading until needed
    embedding_model = None

vector_index = None
chunk_texts: List[str] = []

FAISS_INDEX_PATH = "faiss.index"
CHUNKS_PATH = "faiss_chunks.json"

def save_faiss_index(index, chunks, index_path=FAISS_INDEX_PATH, chunks_path=CHUNKS_PATH):
    if index is None:
        logger.debug("No FAISS index to save.")
        return
    try:
        faiss.write_index(index, index_path)
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        logger.info("FAISS index and chunks saved.")
    except Exception as e:
        logger.exception("Failed to save FAISS index: %s", e)

def load_faiss_index(index_path=FAISS_INDEX_PATH, chunks_path=CHUNKS_PATH):
    if os.path.exists(index_path) and os.path.exists(chunks_path):
        try:
            idx = faiss.read_index(index_path)
            with open(chunks_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            logger.info("Loaded FAISS index and chunks from disk.")
            return idx, chunks
        except Exception as e:
            logger.exception("Failed to load FAISS index: %s", e)
            return None, []
    return None, []

def _ensure_embedding_model():
    global embedding_model
    if embedding_model is None:
        try:
            embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Loaded SentenceTransformer model.")
        except Exception as e:
            logger.exception("Failed to load embedding model: %s", e)
            raise

def create_embeddings(chunks: List[str], persist: bool = True):
    global vector_index, chunk_texts
    if not chunks:
        logger.debug("No chunks provided to create_embeddings.")
        return
    _ensure_embedding_model()

    # try loading persisted index if not already loaded
    if vector_index is None:
        idx, persisted_chunks = load_faiss_index()
        if idx is not None:
            vector_index = idx
            chunk_texts = persisted_chunks or []

    try:
        embeddings = embedding_model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    except Exception as e:
        logger.exception("Embedding creation failed: %s", e)
        return

    if embeddings is None or len(embeddings) == 0:
        logger.warning("Empty embeddings returned.")
        return

    embeddings = np.asarray(embeddings).astype("float32")
    if embeddings.ndim == 1:
        embeddings = np.expand_dims(embeddings, axis=0)
    dim = embeddings.shape[1]

    if vector_index is None:
        vector_index = faiss.IndexFlatL2(dim)
        vector_index.add(embeddings)
        chunk_texts = chunks.copy()
        logger.info("Created new FAISS index with %d vectors (dim=%d).", embeddings.shape[0], dim)
    else:
        try:
            idx_dim = getattr(vector_index, "d", None)
            # Some faiss indexes use .d, others differ — attempt to infer
            if idx_dim is not None and idx_dim != dim:
                raise RuntimeError("Embedding dimension mismatch with existing FAISS index.")
        except Exception as e:
            logger.warning("FAISS dimension issue: %s; recreating index.", e)
            vector_index = faiss.IndexFlatL2(dim)
            vector_index.add(embeddings)
            chunk_texts = chunks.copy()
            if persist:
                save_faiss_index(vector_index, chunk_texts)
            return

        vector_index.add(embeddings)
        chunk_texts.extend(chunks)
        logger.info("Added %d vectors to existing FAISS index.", embeddings.shape[0])

    if persist:
        save_faiss_index(vector_index, chunk_texts)

def retrieve_relevant(query: str, top_k: int = 5) -> List[str]:
    global vector_index, chunk_texts
    if vector_index is None or not chunk_texts:
        logger.debug("No vector index or chunks available for retrieval.")
        return []
    _ensure_embedding_model()
    try:
        q_emb = embedding_model.encode([query], convert_to_numpy=True)
    except Exception as e:
        logger.exception("Failed to embed query for retrieval: %s", e)
        return []
    q_emb = np.asarray(q_emb).astype("float32")
    if q_emb.ndim == 1:
        q_emb = np.expand_dims(q_emb, axis=0)
    try:
        D, I = vector_index.search(q_emb, top_k)
    except Exception as e:
        logger.exception("FAISS search failed: %s", e)
        return []
    results: List[str] = []
    for idx in I[0]:
        if 0 <= idx < len(chunk_texts):
            results.append(chunk_texts[idx])
    return results

def chunk_text_paragraphs(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    if not text:
        return []
    # safety: ensure reasonable overlap
    overlap = min(max(0, overlap), max(0, chunk_size - 1))
    parts = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[str] = []
    for p in parts:
        if len(p) <= chunk_size:
            chunks.append(p)
        else:
            start = 0
            while start < len(p):
                end = start + chunk_size
                chunks.append(p[start:end].strip())
                start = max(0, end - overlap)
    merged: List[str] = []
    for c in chunks:
        if merged and len(merged[-1]) + len(c) < chunk_size * 0.5:
            merged[-1] = merged[-1] + "\n\n" + c
        else:
            merged.append(c)
    return merged

# --------------------------- 6) Gemini call ---------------------------
async def ask_gemini_techmate(user_context: dict, page_snippets: List[dict], max_retries: int = 3) -> TechMateOutput:
    model = genai.GenerativeModel(MODEL_NAME, system_instruction=TECHMATE_SYSTEM_PROMPT)
    prompt_text = (
        "Generate a full troubleshooting plan for the user's issue. "
        "Output must match TechMateOutput schema exactly and be valid JSON.\n\n"
        f"JSON Schema:\n{json.dumps(TechMateOutput.model_json_schema(), indent=2)}\n\n"
        f"User context:\n{json.dumps(user_context, indent=2, ensure_ascii=False)}\n\n"
        f"Web snippets:\n{json.dumps(page_snippets, indent=2, ensure_ascii=False)}\n\n"
        "Output ONLY valid JSON. No commentary before or after JSON."
    )
    prompt = {"role": "user", "parts": [{"text": prompt_text}]}
    generation_config = genai.GenerationConfig(response_mime_type="application/json", temperature=0.2)

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = await model.generate_content_async(prompt, generation_config=generation_config)
            text = getattr(resp, "text", None) or str(resp)
            # try direct JSON parse, fallback to regex-block extraction
            try:
                data = json.loads(text)
            except Exception:
                m = re.search(r"(\{(?:.|\n)*\})", text, re.DOTALL)
                if not m:
                    raise ValueError("No JSON object found in model output.")
                data = json.loads(m.group(1))
            validated = TechMateOutput.model_validate(data)
            return validated
        except Exception as e:
            last_err = e
            logger.exception("Gemini attempt %d failed: %s", attempt + 1, e)
            await asyncio.sleep(0.5 * (attempt + 1))

    logger.error("Gemini generation failed after %d attempts: %s", max_retries, last_err)
    # Fallback plan (structured)
    fallback = TechMateOutput(
        issue_summary=user_context.get("query", "Unknown issue"),
        likely_causes=["Unable to generate plan due to LLM error or network issues."],
        plan_overview=["Fallback: basic troubleshooting steps provided."],
        steps=[
            Step(
                id="fallback-1",
                title="Restart device and network",
                rationale="A reboot often clears transient states.",
                action="Restart the device and router/modem if appropriate. Reconnect and test.",
                expect="Network/connectivity should be restored or show improved behaviour."
            )
        ],
        confidence=0.0,
    )
    return fallback

# --------------------------- query normalization + cache helpers ---------------------------
def normalize_query(query: str) -> str:
    q = query.lower()
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"[^a-z0-9\s\-]", " ", q)
    q = q.strip()
    # collapse spaces and replace with hyphen for filenames
    return re.sub(r"\s+", "-", q)

PLANS_DIR = Path("plans")
PLANS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_FILE = "techmate_cache.json"

def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Failed to read cache file: %s", e)
            return {"queries": []}
    return {"queries": []}

def save_cache(cache: dict):
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception as e:
        logger.exception("Failed to save cache: %s", e)

CACHE_SIMILARITY_THRESHOLD = 0.86

def add_to_cache(query: str, answer: dict, cache: dict):
    try:
        _ensure_embedding_model()
        norm = normalize_query(query)
        emb = embedding_model.encode([query], convert_to_numpy=True)[0].astype("float32").tolist()
        cache.setdefault("queries", []).append({"query": norm, "answer": answer, "embedding": emb})
        save_cache(cache)
        logger.debug("Added query to cache: %s", norm)
    except Exception as e:
        logger.exception("Failed to add to cache: %s", e)

def search_cache(query: str, cache: dict) -> Optional[dict]:
    if not cache.get("queries"):
        return None
    norm = normalize_query(query)
    # direct exact-match check first
    for entry in cache["queries"]:
        if entry.get("query") == norm:
            logger.debug("Cache exact match found for: %s", norm)
            return entry["answer"]
    try:
        _ensure_embedding_model()
        q_emb = embedding_model.encode([query], convert_to_numpy=True)[0].astype("float32")
    except Exception as e:
        logger.exception("Failed to embed query for cache search: %s", e)
        return None

    best_score = -1.0
    best_entry = None
    for entry in cache["queries"]:
        emb = np.array(entry.get("embedding", []), dtype="float32")
        if emb.size == 0:
            continue
        denom = (np.linalg.norm(q_emb) * np.linalg.norm(emb))
        if denom == 0:
            continue
        sim = float(np.dot(q_emb, emb) / denom)
        if sim > best_score:
            best_score = sim
            best_entry = entry
    logger.debug("Cache best_score=%s for query=%s", best_score, query)
    if best_entry and best_score >= CACHE_SIMILARITY_THRESHOLD:
        return best_entry["answer"]
    return None

# --------------------------- 7) Main agent loop with RAG ---------------------------
async def techmate_agent(query: str, device: str = "Windows laptop",
                         os_name: Literal["Windows", "macOS", "Linux"] = "Windows",
                         symptoms: Optional[List[str]] = None,
                         constraints: Optional[List[str]] = None) -> TechMateOutput:
    cache = load_cache()

    cached_answer = search_cache(query, cache)
    if cached_answer:
        try:
            return TechMateOutput.model_validate(cached_answer)
        except Exception:
            logger.warning("Cached result failed validation, regenerating.")

    results = await serpapi_search(query, num=5)
    if not results:
        logger.warning("No search results from SerpAPI, proceeding with empty snippets.")
        results = []

    urls: List[str] = []
    for res in results[:10]:
        url = res.get("link") or res.get("url")
        if url:
            urls.append(url)

    all_chunks: List[str] = []
    if urls:
        fetched = await fetch_pages_parallel(urls, max_chars=20000)
        for url, text in fetched:
            if not text:
                snippet = next((r.get("snippet") for r in results if (r.get("link") == url or r.get("url") == url)), "")
                if snippet:
                    all_chunks.extend(chunk_text_paragraphs(snippet))
                continue
            all_chunks.extend(chunk_text_paragraphs(text))

    if not all_chunks and results:
        for res in results[:5]:
            snippet = res.get("snippet", "")
            if snippet:
                all_chunks.extend(chunk_text_paragraphs(snippet))

    try:
        create_embeddings(all_chunks)
    except Exception as e:
        logger.exception("create_embeddings error: %s", e)

    retrieved_chunks = retrieve_relevant(query, top_k=5)
    page_snippets = [{"url": "RAG-source", "excerpt": chunk} for chunk in retrieved_chunks]

    user_ctx = {
        "query": query,
        "device": device,
        "os": os_name,
        "symptoms": symptoms or [],
        "constraints": constraints or ["Prefer safe, built-in solutions first"]
    }

    plan = await ask_gemini_techmate(user_ctx, page_snippets)

    try:
        add_to_cache(query, plan.model_dump(), cache)
    except Exception as e:
        logger.exception("Failed to cache plan: %s", e)

    return plan

# --------------------------- 8) get_or_create_plan helper ---------------------------
async def generate_plan_with_search(query: str, device: str = "Windows laptop", os_name: str = "Windows"):
    """Wrapper that generates a TechMateOutput via the normal techmate_agent pipeline."""
    return await techmate_agent(query=query, device=device, os_name=os_name)

async def get_or_create_plan(query: str, device: str = "Windows laptop", os_name: str = "Windows"):
    """Check plans/ folder for a cached JSON; if missing, generate and save it."""
    normalized = normalize_query(query)
    safe_name = f"{normalized}.json"
    plan_path = PLANS_DIR / safe_name
    if plan_path.exists():
        try:
            with open(plan_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Failed to read saved plan file: %s; regenerating.", e)
    plan = await generate_plan_with_search(query, device=device, os_name=os_name)
    plan_dict = plan.model_dump()
    try:
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(plan_dict, f, indent=2)
        logger.info("Saved plan to %s", plan_path)
    except Exception as e:
        logger.exception("Failed to save plan to disk: %s", e)
    return plan_dict

# --------------------------- 9) Interactive session manager ---------------------------
SESSION_STORE: dict = {}

async def start_troubleshooting_session(session_id: str, query: str,
                                        device: str = "Windows laptop",
                                        os_name: str = "Windows") -> str:
    plan = await get_or_create_plan(query, device=device, os_name=os_name)
    SESSION_STORE[session_id] = {
        "plan": plan,
        "current_step_index": 0,
        "resolved": False
    }
    steps = plan.get("steps", [])
    first_step = steps[0] if steps else None
    if not first_step:
        return f"No troubleshooting steps were generated for: {plan.get('issue_summary','Unknown')}"
    response_text = (
        f"**Issue Summary:** {plan.get('issue_summary')}\n\n"
        f"**Step 1 – {first_step.get('title','Unnamed step')}:** {first_step.get('action','')}\n\n"
        f"💡 *Expected Result:* {first_step.get('expect','')}"
    )
    return response_text

def user_feedback(session_id: str, solved: bool) -> str:
    if session_id not in SESSION_STORE:
        return "⚠️ No active session found. Please start troubleshooting again."
    session = SESSION_STORE[session_id]
    plan_data = session.get("plan", {})
    steps = plan_data.get("steps", [])
    index = session.get("current_step_index", 0)
    if solved:
        session["resolved"] = True
        return "🎉 Great! I'm glad that solved your issue. Session closed."
    next_index = index + 1
    if next_index < len(steps):
        session["current_step_index"] = next_index
        step = steps[next_index]
        return (
            f"Let's try **Step {next_index + 1} – {step.get('title','Unnamed step')}**:\n\n"
            f"{step.get('action','')}\n\n"
            f"💡 *Expected Result:* {step.get('expect','')}"
        )
    else:
        session["resolved"] = False
        return (
            "😔 Sorry, we've tried all known steps but the issue persists. "
            "I recommend contacting human support for further assistance."
        )
# ------------------- Helper: get step action as text -------------------
async def get_step_details_text(session_id: str, step_index: int) -> str:
    """
    Returns a WhatsApp-friendly text for a given step in a session.
    Calls Gemini only if necessary to expand detail.
    """
    session = SESSION_STORE.get(session_id)
    if not session or not session.get("plan"):
        return "No active troubleshooting plan found."

    plan_data = session["plan"]
    steps = plan_data.get("steps", [])
    if step_index >= len(steps):
        return "No step found at that index."

    step = steps[step_index]

    # Optionally expand with LLM for extra detail
    try:
        from techmate_agent import ask_gemini_techmate
        expanded_plan = await ask_gemini_techmate(
            {"query": plan_data.get("issue_summary"),
             "device": "Unknown",
             "os": "Unknown"},
            [{"url": "current-step", "excerpt": str(step)}]
        )
        # Return only the first step's action
        if expanded_plan.steps:
            return expanded_plan.steps[0].action
        return step["action"]
    except Exception:
        return step["action"]

# --------------------------- 10) demo main ---------------------------
if __name__ == "__main__":
    async def _demo():
        q = input("Enter issue: ").strip()
        if not q:
            print("Please provide a non-empty issue description.")
            return
        plan = await get_or_create_plan(q)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
    asyncio.run(_demo())
