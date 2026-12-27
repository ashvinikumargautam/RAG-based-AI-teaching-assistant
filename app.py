"""Stateless, zero-database FastAPI backend for the LectureLens RAG Teaching Assistant.

All user data (chat history, bookmarks, notes, custom imported transcripts, optional BYOK API key)
is stored exclusively on the user's device in browser localStorage.
"""

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from preprocess_json import load_dotenv, merge_chunks
from process_incoming import (
    DEFAULT_GEMINI_EMBED_MODEL,
    DEFAULT_GEMINI_LLM_MODEL,
    build_user_message,
    create_gemini_embedding,
    format_timestamp,
    gemini_inference,
)

BASE_DIR = Path(__file__).resolve().parent
JSONS_DIR = BASE_DIR / "jsons"
STATIC_DIR = BASE_DIR / "static"
EMBEDDINGS_PATH = BASE_DIR / "embeddings.joblib"

ALLOWED_LLM_MODELS = {"gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-helium"}

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "give", "how", "i", "in", "into", "is", "it", "me", "my", "of",
    "on", "or", "tell", "that", "the", "their", "this", "to", "us", "was", "we",
    "what", "when", "where", "which", "who", "why", "will", "with", "you", "your",
    "about", "explain", "describe", "please", "taught", "video", "course", "lecture",
}

load_dotenv(BASE_DIR / ".env")

app = FastAPI(
    title="LectureLens — RAG AI Teaching Assistant API",
    description="Stateless backend with zero server database. Powered by free-tier Gemini & BM25 fallback.",
    version="1.0.0",
)


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with light stopword removal."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [t for t in tokens if len(t) > 1 and t not in STOP_WORDS]
    return filtered or tokens


def _load_built_in_chunks() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and merge all transcript JSONs from `jsons/` into clean ~40s overlapping chunks."""
    all_chunks: list[dict[str, Any]] = []
    lectures: dict[str, dict[str, Any]] = {}
    if not JSONS_DIR.exists():
        return all_chunks, lectures

    chunk_id = 0
    for json_path in sorted(p for p in JSONS_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".json"):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw_chunks = payload.get("chunks", [])
        merged = merge_chunks(raw_chunks, target_duration=40.0, overlap_duration=5.0)
        if not merged:
            continue

        number = str(merged[0]["number"])
        title = str(merged[0]["title"])
        duration_sec = max(c["end"] for c in merged)

        lecture_chunk_indices: list[int] = []
        for idx, chunk in enumerate(merged):
            rec = {
                "chunk_id": chunk_id,
                "number": str(chunk["number"]),
                "title": str(chunk["title"]),
                "start": float(chunk["start"]),
                "end": float(chunk["end"]),
                "start_formatted": format_timestamp(chunk["start"]),
                "end_formatted": format_timestamp(chunk["end"]),
                "text": str(chunk["text"]),
                "order": idx,
                "source": "builtin",
            }
            all_chunks.append(rec)
            lecture_chunk_indices.append(chunk_id)
            chunk_id += 1

        lectures[number] = {
            "number": number,
            "title": title,
            "duration_seconds": round(duration_sec, 1),
            "duration_formatted": format_timestamp(duration_sec),
            "raw_segments": len(raw_chunks),
            "chunk_count": len(merged),
            "preview": merged[0]["text"][:180].strip(),
            "_sort_num": int(number) if number.isdigit() else 999999,
        }

    return all_chunks, lectures


def _try_load_vector_index() -> dict[str, Any] | None:
    """Optionally load `embeddings.joblib` if numpy/joblib are installed in this runtime."""
    if not EMBEDDINGS_PATH.exists():
        return None
    try:
        import joblib
        import numpy as np
    except ImportError:
        return None

    try:
        df = joblib.load(EMBEDDINGS_PATH)
        if df is None or len(df) == 0 or "embedding" not in df.columns:
            return None
        matrix = np.vstack(df["embedding"].to_numpy()).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normalized = matrix / norms
        records = []
        for idx, (_, row) in enumerate(df.iterrows()):
            records.append({
                "chunk_id": idx,
                "number": str(row["number"]),
                "title": str(row["title"]),
                "start": float(row["start"]),
                "end": float(row["end"]),
                "start_formatted": format_timestamp(row["start"]),
                "end_formatted": format_timestamp(row["end"]),
                "text": str(row["text"]),
                "source": "builtin",
            })
        return {
            "matrix": normalized,
            "dim": int(normalized.shape[1]),
            "embed_model": getattr(df, "attrs", {}).get("embed_model", ""),
            "provider": getattr(df, "attrs", {}).get("provider", ""),
            "records": records,
        }
    except Exception:
        return None


CHUNKS, LECTURES = _load_built_in_chunks()
VECTOR_INDEX = _try_load_vector_index()


def _bm25_search(
    query: str,
    pool: list[dict[str, Any]],
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Pure-Python BM25 + exact-phrase boost retrieval (zero heavy ML dependencies)."""
    if not pool:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    query_lower = query.lower().strip()
    docs_tokens = [_tokenize(f"{c.get('title', '')} {c.get('text', '')}") for c in pool]
    doc_lens = [len(dt) for dt in docs_tokens]
    avgdl = sum(doc_lens) / len(doc_lens) if doc_lens else 1.0
    n_docs = len(pool)

    # Document frequency per term
    df_counts: Counter[str] = Counter()
    for dt in docs_tokens:
        for term in set(dt):
            df_counts[term] += 1

    # IDF scores
    idf = {
        term: math.log(1.0 + (n_docs - df_counts[term] + 0.5) / (df_counts[term] + 0.5))
        for term in set(query_tokens)
    }

    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, chunk in enumerate(pool):
        dt = docs_tokens[idx]
        if not dt:
            continue
        tf = Counter(dt)
        score = 0.0
        dl = doc_lens[idx]
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += idf[term] * (freq * (k1 + 1.0) / denom)

        # Mild boost when the exact multi-word phrase appears in title or transcript
        haystack = f"{chunk.get('title', '')} {chunk.get('text', '')}".lower()
        if len(query_lower) >= 4 and query_lower in haystack:
            score += 2.5

        if score > 0:
            scored.append((score, chunk))

    if not scored:
        return []

    scored.sort(key=lambda pair: pair[0], reverse=True)
    max_score = scored[0][0]

    # Normalize BM25 score into an intuitive 0..1 display relevance score
    results: list[dict[str, Any]] = []
    for raw_score, chunk in scored[:top_k]:
        norm_score = round(min(0.99, (raw_score / max_score) * 0.92 + 0.04), 3)
        results.append({
            "chunk_id": chunk["chunk_id"],
            "number": str(chunk["number"]),
            "title": str(chunk["title"]),
            "start": float(chunk["start"]),
            "end": float(chunk["end"]),
            "start_formatted": chunk.get("start_formatted") or format_timestamp(chunk["start"]),
            "end_formatted": chunk.get("end_formatted") or format_timestamp(chunk["end"]),
            "text": str(chunk["text"]),
            "score": norm_score,
            "raw_score": round(raw_score, 3),
            "source": chunk.get("source", "builtin"),
        })
    return results


def _semantic_search(
    query: str,
    api_key: str,
    video_filter: str | None,
    top_k: int,
    min_similarity: float = 0.45,
) -> list[dict[str, Any]] | None:
    """Run Gemini vector similarity search when a compatible `embeddings.joblib` is loaded."""
    if VECTOR_INDEX is None or not api_key:
        return None
    if VECTOR_INDEX["provider"] and VECTOR_INDEX["provider"] != "gemini":
        return None
    if VECTOR_INDEX["dim"] not in {768, 1536, 3072}:
        return None

    import numpy as np

    embed_model = os.environ.get("GEMINI_EMBED_MODEL", DEFAULT_GEMINI_EMBED_MODEL)
    q_emb = create_gemini_embedding(query, api_key=api_key, model=embed_model)
    q_vec = np.asarray(q_emb, dtype=np.float32)
    if q_vec.shape[0] != VECTOR_INDEX["dim"]:
        return None
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return None
    q_vec = q_vec / q_norm

    scores = VECTOR_INDEX["matrix"] @ q_vec
    ranked = np.argsort(scores)[::-1]

    results: list[dict[str, Any]] = []
    for idx in ranked:
        rec = VECTOR_INDEX["records"][int(idx)]
        if video_filter and video_filter != "all" and rec["number"] != video_filter:
            continue
        score = float(scores[int(idx)])
        if score < min_similarity:
            continue
        results.append({**rec, "score": round(score, 3)})
        if len(results) >= top_k:
            break
    return results


def _build_local_fallback_answer(query: str, matches: list[dict[str, Any]], reason: str) -> str:
    """Create a concise transcript-grounded summary when no LLM API key is configured or rate-limited."""
    lines = [
        f"Here are the most relevant moments found directly in the lecture transcripts for **\"{query}\"** ({reason}):",
        "",
    ]
    for m in matches[:4]:
        snippet = m["text"]
        if len(snippet) > 260:
            snippet = snippet[:257].rsplit(" ", 1)[0] + "..."
        lines.append(
            f"- **Video {m['number']} — {m['title']}** ({m['start_formatted']} to {m['end_formatted']}): {snippet}"
        )
    lines.append("")
    lines.append("Add a free Gemini API key in **Settings** (stored only in your browser) for synthesized AI explanations.")
    return "\n".join(lines)


class CustomChunkInput(BaseModel):
    number: str = Field(default="Custom")
    title: str = Field(default="Imported Lecture", max_length=200)
    start: float = Field(default=0.0, ge=0.0)
    end: float = Field(default=0.0, ge=0.0)
    text: str = Field(min_length=1, max_length=4000)


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    video_filter: str | None = Field(default="all")
    top_k: int = Field(default=5, ge=1, le=8)
    llm_model: str | None = Field(default=None)
    custom_chunks: list[CustomChunkInput] | None = Field(default=None)


@app.get("/api/health")
def health() -> dict[str, Any]:
    has_server_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    total_duration = sum(l["duration_seconds"] for l in LECTURES.values())
    retrieval_engine = (
        "gemini-semantic"
        if (VECTOR_INDEX and VECTOR_INDEX["provider"] == "gemini" and has_server_key)
        else "bm25-hybrid"
    )
    return {
        "status": "ok",
        "lecture_count": len(LECTURES),
        "chunk_count": len(CHUNKS),
        "total_duration_formatted": format_timestamp(total_duration),
        "has_server_gemini_key": has_server_key,
        "has_vector_index": VECTOR_INDEX is not None,
        "retrieval_engine": retrieval_engine,
        "default_llm_model": os.environ.get("GEMINI_LLM_MODEL", DEFAULT_GEMINI_LLM_MODEL),
        "allowed_llm_models": sorted(ALLOWED_LLM_MODELS),
        "storage_mode": "client-device-only",
    }


@app.get("/api/lectures")
def list_lectures() -> dict[str, Any]:
    ordered = sorted(LECTURES.values(), key=lambda x: x["_sort_num"])
    cleaned = [
        {k: v for k, v in lec.items() if not k.startswith("_")}
        for lec in ordered
    ]
    return {"lectures": cleaned}


@app.get("/api/lectures/{number}")
def get_lecture_detail(number: str) -> dict[str, Any]:
    lecture = LECTURES.get(str(number))
    if not lecture:
        raise HTTPException(status_code=404, detail=f"Lecture '{number}' not found.")
    chunks = [c for c in CHUNKS if c["number"] == str(number)]
    return {
        "lecture": {k: v for k, v in lecture.items() if not k.startswith("_")},
        "chunks": chunks,
    }


@app.post("/api/ask")
def ask(
    req: AskRequest,
    x_gemini_api_key: str | None = Header(default=None),
) -> JSONResponse:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Prefer visitor's browser-stored BYOK key (never persisted on server); fall back to server env var
    user_key = (x_gemini_api_key or "").strip()
    server_key = os.environ.get("GEMINI_API_KEY", "").strip()
    api_key = user_key or server_key
    key_source = "byok" if user_key else ("server" if server_key else "none")

    llm_model = req.llm_model or os.environ.get("GEMINI_LLM_MODEL", DEFAULT_GEMINI_LLM_MODEL)
    if llm_model not in ALLOWED_LLM_MODELS:
        llm_model = DEFAULT_GEMINI_LLM_MODEL

    # Build candidate pool from built-in lectures + transient client-imported chunks
    pool = [
        c for c in CHUNKS
        if not req.video_filter or req.video_filter == "all" or c["number"] == req.video_filter
    ]
    custom_added = 0
    if req.custom_chunks:
        next_id = 100000
        for item in req.custom_chunks[:400]:
            if req.video_filter and req.video_filter != "all" and item.number != req.video_filter:
                continue
            pool.append({
                "chunk_id": next_id,
                "number": item.number,
                "title": item.title,
                "start": float(item.start),
                "end": max(float(item.start), float(item.end)),
                "start_formatted": format_timestamp(item.start),
                "end_formatted": format_timestamp(max(item.start, item.end)),
                "text": item.text.strip(),
                "source": "custom",
            })
            next_id += 1
            custom_added += 1

    # Retrieve matching excerpts (semantic Gemini if available & no custom chunks; otherwise BM25)
    matches: list[dict[str, Any]] = []
    retrieval_used = "bm25"
    semantic_warning: str | None = None

    if api_key and VECTOR_INDEX is not None and custom_added == 0:
        try:
            sem_matches = _semantic_search(
                query=query,
                api_key=api_key,
                video_filter=req.video_filter,
                top_k=req.top_k,
            )
            if sem_matches is not None:
                matches = sem_matches
                retrieval_used = "gemini-semantic"
        except Exception as exc:
            semantic_warning = f"Semantic search unavailable, used BM25 fallback ({type(exc).__name__})."

    if retrieval_used != "gemini-semantic":
        matches = _bm25_search(query, pool, top_k=req.top_k)

    if not matches:
        return JSONResponse({
            "answer": (
                "I can only answer questions covered by the available lecture transcripts, "
                "and I couldn't find a matching section for that question. Try rephrasing or switching the lecture filter to **All Lectures**."
            ),
            "matches": [],
            "retrieval_used": retrieval_used,
            "generation_mode": "guardrail",
            "llm_model": None,
            "key_source": key_source,
            "warning": semantic_warning,
        })

    # Generate answer with free-tier Gemini if key is available, else return crisp transcript preview
    generation_mode = "local-excerpt-preview"
    used_model: str | None = None
    warning = semantic_warning

    if api_key:
        try:
            user_message = build_user_message(query, matches)
            answer = gemini_inference(user_message, api_key=api_key, model=llm_model, timeout=60)
            generation_mode = "gemini"
            used_model = llm_model
        except Exception as exc:
            short_err = str(exc)
            if "429" in short_err:
                warning = "Gemini free-tier rate limit reached; showing direct transcript matches instead."
            else:
                warning = "Gemini answer generation failed; showing direct transcript matches instead."
            answer = _build_local_fallback_answer(query, matches, "Gemini unavailable right now")
    else:
        answer = _build_local_fallback_answer(query, matches, "no API key set")

    return JSONResponse({
        "answer": answer,
        "matches": matches,
        "retrieval_used": retrieval_used,
        "generation_mode": generation_mode,
        "llm_model": used_model,
        "key_source": key_source,
        "warning": warning,
    })


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend assets not found.")
    return FileResponse(str(index_file))


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
