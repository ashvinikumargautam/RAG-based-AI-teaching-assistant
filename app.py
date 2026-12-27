"""Stateless, zero-database FastAPI backend for the LectureLens RAG Teaching Assistant.

All user data (chat history, bookmarks, notes, custom imported transcripts, optional BYOK API key)
is stored exclusively on the user's device in browser localStorage.
"""

import base64
from collections import Counter
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mp3_to_jsons import deduplicate_segments
from preprocess_json import load_dotenv, merge_chunks
from process_incoming import (
    DEFAULT_GEMINI_EMBED_MODEL,
    DEFAULT_GEMINI_LLM_MODEL,
    GEMINI_API_BASE,
    _post_with_retry,
    build_user_message,
    create_gemini_embedding,
    extract_gemini_text,
    format_timestamp,
    gemini_inference,
)

BASE_DIR = Path(__file__).resolve().parent
JSONS_DIR = BASE_DIR / "jsons"
STATIC_DIR = BASE_DIR / "static"
EMBEDDINGS_PATH = BASE_DIR / "embeddings.joblib"

ALLOWED_LLM_MODELS = {"gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-helium"}
ALLOWED_WHISPER_MODELS = {"tiny", "base", "small"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
MIME_BY_EXT = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".m4a": "audio/m4a",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".m4v": "video/mp4",
}
MAX_GEMINI_UPLOAD_MB = 20
MAX_WHISPER_UPLOAD_MB = 200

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


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def _has_whisper() -> bool:
    spec = importlib.util.find_spec("whisper")
    # Guard against empty namespace packages
    return spec is not None and spec.origin is not None


def _parse_seconds(value: Any) -> float:
    """Parse numeric seconds or 'MM:SS' / 'HH:MM:SS' string into float seconds."""
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value or "0").strip()
    if ":" in text:
        parts = text.split(":")
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            return 0.0
        if len(nums) == 2:
            return max(0.0, nums[0] * 60 + nums[1])
        if len(nums) == 3:
            return max(0.0, nums[0] * 3600 + nums[1] * 60 + nums[2])
    try:
        return max(0.0, float(text))
    except ValueError:
        return 0.0


def _convert_video_to_mp3(input_path: Path, output_mp3: Path) -> None:
    """Extract audio stream from a video file into MP3 using ffmpeg."""
    cmd = ["ffmpeg", "-y", "-i", str(input_path), "-vn", "-acodec", "libmp3lame", "-q:a", "4", str(output_mp3)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        err_tail = exc.stderr.decode("utf-8", errors="ignore")[-240:]
        raise RuntimeError(f"ffmpeg conversion failed: {err_tail}") from exc


def _transcribe_with_whisper(
    audio_path: Path,
    number: str,
    title: str,
    model_name: str = "base",
    language: str = "auto",
    task: str = "translate",
) -> tuple[list[dict[str, Any]], str]:
    """Run local Whisper on an MP3/audio file and return deduplicated segments + full text."""
    import whisper

    model = whisper.load_model(model_name)
    kwargs: dict[str, Any] = {
        "task": task,
        "word_timestamps": False,
        "condition_on_previous_text": False,
    }
    if language and language.lower() != "auto":
        kwargs["language"] = language
    result = model.transcribe(audio=str(audio_path), **kwargs)
    segments = deduplicate_segments(result.get("segments", []), number, title)
    return segments, str(result.get("text", "")).strip()


def _transcribe_with_gemini(
    media_path: Path,
    mime_type: str,
    api_key: str,
    number: str,
    title: str,
    language: str = "auto",
    task: str = "translate",
    model: str = DEFAULT_GEMINI_LLM_MODEL,
) -> tuple[list[dict[str, Any]], str]:
    """Transcribe/translate audio or video inline via free-tier Gemini into timestamped segments."""
    b64_data = base64.b64encode(media_path.read_bytes()).decode("ascii")
    lang_hint = (
        f"The spoken language is '{language}'."
        if language and language.lower() != "auto"
        else "Auto-detect the spoken language."
    )
    action_hint = (
        "Translate everything into clear, natural English."
        if task == "translate"
        else "Transcribe in the original spoken language."
    )
    prompt = (
        f"Listen to this lecture recording and produce an accurate timestamped transcript. "
        f"{lang_hint} {action_hint} "
        "Return ONLY a JSON array where each item has exactly three keys: "
        '{"start": <number in seconds>, "end": <number in seconds>, "text": "<spoken text>"}. '
        "Break segments roughly every 5 to 15 seconds on natural sentence boundaries. "
        "Ensure timestamps increase chronologically and end >= start."
    )
    endpoint = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": mime_type, "data": b64_data}},
            ],
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
        },
    }
    data = _post_with_retry(endpoint, headers=headers, payload=payload, timeout=180)
    raw_text = extract_gemini_text(data)
    # Strip optional code fences if any
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise RuntimeError("Gemini did not return a JSON array of transcript segments.")

    raw_segments: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        start = _parse_seconds(item.get("start", 0))
        end = max(start, _parse_seconds(item.get("end", start)))
        raw_segments.append({"number": number, "title": title, "start": start, "end": end, "text": text})

    segments = deduplicate_segments(raw_segments, number, title)
    full_text = " ".join(seg["text"] for seg in segments)
    return segments, full_text


@app.get("/api/health")
def health() -> dict[str, Any]:
    has_server_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    has_ffmpeg = _has_ffmpeg()
    has_whisper = _has_whisper()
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
        "has_ffmpeg": has_ffmpeg,
        "has_whisper": has_whisper,
        "max_gemini_upload_mb": MAX_GEMINI_UPLOAD_MB,
        "max_whisper_upload_mb": MAX_WHISPER_UPLOAD_MB,
        "retrieval_engine": retrieval_engine,
        "default_llm_model": os.environ.get("GEMINI_LLM_MODEL", DEFAULT_GEMINI_LLM_MODEL),
        "allowed_llm_models": sorted(ALLOWED_LLM_MODELS),
        "storage_mode": "client-device-only",
    }


@app.post("/api/upload-media")
async def upload_media(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    language: str = Form(default="auto"),
    task: str = Form(default="translate"),
    mode: str = Form(default="auto"),
    whisper_model: str = Form(default="base"),
    x_gemini_api_key: str | None = Header(default=None),
) -> JSONResponse:
    """Accept a video/audio file, convert to MP3 when ffmpeg is available, extract timestamped text,
    delete temp files immediately, and return merged chunks for client-side localStorage saving."""
    original_name = Path(file.filename or "lecture.mp4").name
    ext = Path(original_name).suffix.lower()
    if ext not in MEDIA_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Upload MP4, WEBM, MOV, MKV, MP3, WAV, M4A, OGG, or FLAC.",
        )

    if task not in {"translate", "transcribe"}:
        task = "translate"
    if whisper_model not in ALLOWED_WHISPER_MODELS:
        whisper_model = "base"

    has_ffmpeg = _has_ffmpeg()
    has_whisper = _has_whisper()
    api_key = (x_gemini_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()

    # Resolve transcription engine
    if mode == "whisper":
        if not has_whisper:
            raise HTTPException(
                status_code=400,
                detail="Local Whisper is not installed on this server. Switch to Gemini mode or run 'pip install -r requirements.txt' locally.",
            )
        engine = "whisper"
    elif mode == "gemini":
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key required for cloud transcription. Add your free key in Settings.",
            )
        engine = "gemini"
    else:
        if has_whisper and (ext in AUDIO_EXTENSIONS or has_ffmpeg):
            engine = "whisper"
        elif api_key:
            engine = "gemini"
        else:
            raise HTTPException(
                status_code=400,
                detail="To transcribe videos/audio, add a free Gemini API key in Settings (or install ffmpeg + openai-whisper locally).",
            )

    max_mb = MAX_WHISPER_UPLOAD_MB if engine == "whisper" else MAX_GEMINI_UPLOAD_MB
    max_bytes = max_mb * 1024 * 1024
    lecture_title = (title.strip() or Path(original_name).stem.replace("_", " ").strip() or "Uploaded Lecture")[:120]
    lecture_number = f"c_{int(time.time())}"

    converted_to_mp3 = False
    with tempfile.TemporaryDirectory(prefix="lecturelens_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        upload_path = tmp_root / f"input{ext}"
        total_bytes = 0

        try:
            with upload_path.open("wb") as out_f:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File exceeds the {max_mb} MB limit for {engine} mode.",
                        )
                    out_f.write(chunk)
        finally:
            await file.close()

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        media_for_stt = upload_path
        mime_type = MIME_BY_EXT.get(ext, "application/octet-stream")

        # Convert video -> MP3 whenever ffmpeg is available (saves bandwidth & matches core pipeline)
        if ext in VIDEO_EXTENSIONS and has_ffmpeg:
            mp3_path = tmp_root / "audio.mp3"
            try:
                _convert_video_to_mp3(upload_path, mp3_path)
                media_for_stt = mp3_path
                mime_type = "audio/mp3"
                converted_to_mp3 = True
            except RuntimeError as exc:
                if engine == "whisper":
                    raise HTTPException(status_code=500, detail=str(exc)) from exc
                # For Gemini, fall back to sending the original video inline if ffmpeg fails

        try:
            if engine == "whisper":
                raw_segments, full_text = _transcribe_with_whisper(
                    audio_path=media_for_stt,
                    number=lecture_number,
                    title=lecture_title,
                    model_name=whisper_model,
                    language=language,
                    task=task,
                )
            else:
                llm_model = os.environ.get("GEMINI_LLM_MODEL", DEFAULT_GEMINI_LLM_MODEL)
                if llm_model not in ALLOWED_LLM_MODELS:
                    llm_model = DEFAULT_GEMINI_LLM_MODEL
                raw_segments, full_text = _transcribe_with_gemini(
                    media_path=media_for_stt,
                    mime_type=mime_type,
                    api_key=api_key,
                    number=lecture_number,
                    title=lecture_title,
                    language=language,
                    task=task,
                    model=llm_model,
                )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Transcription failed ({engine}): {str(exc)[:260]}",
            ) from exc

    if not raw_segments:
        raise HTTPException(
            status_code=422,
            detail="No speech could be extracted from that recording. Try another file or check the language setting.",
        )

    merged = merge_chunks(raw_segments, target_duration=40.0, overlap_duration=5.0)
    duration_sec = max((c["end"] for c in merged), default=0.0)
    formatted_chunks = [
        {
            "number": lecture_number,
            "title": lecture_title,
            "start": float(c["start"]),
            "end": float(c["end"]),
            "start_formatted": format_timestamp(c["start"]),
            "end_formatted": format_timestamp(c["end"]),
            "text": str(c["text"]),
        }
        for c in merged
    ]

    return JSONResponse({
        "number": lecture_number,
        "title": lecture_title,
        "duration_seconds": round(duration_sec, 1),
        "duration_formatted": format_timestamp(duration_sec),
        "raw_segments": len(raw_segments),
        "chunk_count": len(formatted_chunks),
        "chunks": formatted_chunks,
        "full_text": full_text,
        "engine": "whisper-local" if engine == "whisper" else "gemini-multimodal",
        "converted_to_mp3": converted_to_mp3,
    })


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
