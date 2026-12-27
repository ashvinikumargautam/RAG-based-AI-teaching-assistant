"""Build merged, overlapping transcript chunks and store embeddings in `embeddings.joblib`.

Supports both the free-tier Gemini API (`gemini-embedding-001`) and local Ollama (`bge-m3`).
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_OLLAMA_EMBED_MODEL = "bge-m3"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def load_dotenv(env_path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE pairs from a local `.env` file without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def resolve_provider(explicit: str | None) -> str:
    """Pick 'gemini' when configured with GEMINI_API_KEY, otherwise fall back to 'ollama'."""
    if explicit:
        return explicit
    env_provider = os.environ.get("RAG_PROVIDER", "").strip().lower()
    if env_provider in {"gemini", "ollama"}:
        return env_provider
    return "gemini" if os.environ.get("GEMINI_API_KEY") else "ollama"


def deduplicate_chunks(chunks: list[dict]) -> list[dict]:
    """Drop empty entries and collapse consecutive repeated Whisper hallucination lines."""
    cleaned: list[dict] = []
    prev_text = ""
    for chunk in chunks:
        text = " ".join(str(chunk.get("text", "")).split())
        if not text:
            continue
        start = round(float(chunk["start"]), 2)
        end = max(start, round(float(chunk["end"]), 2))
        if text.lower() == prev_text.lower():
            cleaned[-1]["end"] = max(cleaned[-1]["end"], end)
            continue
        cleaned.append({
            "number": str(chunk["number"]),
            "title": str(chunk["title"]),
            "start": start,
            "end": end,
            "text": text,
        })
        prev_text = text
    return cleaned


def merge_chunks(
    chunks: list[dict],
    target_duration: float = 40.0,
    overlap_duration: float = 5.0,
) -> list[dict]:
    """Merge short subtitle segments into overlapping windows for better RAG retrieval."""
    cleaned = deduplicate_chunks(chunks)
    if not cleaned:
        return []
    if target_duration <= 0:
        return cleaned

    merged: list[dict] = []
    n = len(cleaned)
    i = 0

    while i < n:
        window_start = cleaned[i]["start"]
        j = i
        texts: list[str] = []
        while j < n:
            seg = cleaned[j]
            texts.append(seg["text"])
            window_end = seg["end"]
            j += 1
            if (window_end - window_start) >= target_duration:
                break

        merged.append({
            "number": cleaned[i]["number"],
            "title": cleaned[i]["title"],
            "start": window_start,
            "end": cleaned[j - 1]["end"],
            "text": " ".join(texts),
        })

        if j >= n:
            break

        # Step back to keep roughly `overlap_duration` seconds of context overlap
        if overlap_duration > 0:
            next_i = j
            overlap_target = cleaned[j - 1]["end"] - overlap_duration
            while next_i > i + 1 and cleaned[next_i - 1]["start"] >= overlap_target:
                next_i -= 1
            i = next_i
        else:
            i = j

    return merged


def _extract_retry_delay(response, default_wait: float) -> float:
    """Read retry delay from HTTP headers or Gemini's JSON error body."""
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            return max(1.0, min(float(retry_after) + 1.0, 120.0))
        except ValueError:
            pass

    try:
        err = response.json().get("error", {})
        for detail in err.get("details", []):
            delay = detail.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                return max(1.0, min(float(delay[:-1]) + 2.0, 120.0))
        message = str(err.get("message", ""))
        match = re.search(r"retry in\s+([\d.]+)\s*s", message, flags=re.IGNORECASE)
        if match:
            return max(1.0, min(float(match.group(1)) + 2.0, 120.0))
    except Exception:
        pass

    return min(default_wait, 120.0)


def _post_with_retry(url: str, headers: dict, payload: dict, timeout: int, max_retries: int = 4):
    """POST JSON with smart retry/backoff for Gemini HTTP 429 and transient 5xx errors."""
    import requests

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise RuntimeError(f"Request to {url} failed: {exc}") from exc
            time.sleep(2 ** attempt)
            continue

        if response.status_code in {429, 500, 502, 503, 504} and attempt < max_retries - 1:
            wait_seconds = _extract_retry_delay(response, default_wait=float(2 ** attempt))
            print(
                f"Rate limit or transient error (HTTP {response.status_code}). "
                f"Waiting {math.ceil(wait_seconds)}s before retry {attempt + 1}/{max_retries - 1}..."
            )
            time.sleep(wait_seconds)
            continue

        if not response.ok:
            # Avoid printing headers or secrets in error messages
            try:
                detail = response.json().get("error", {}).get("message", response.text[:300])
            except Exception:
                detail = response.text[:300]
            raise RuntimeError(f"API error HTTP {response.status_code} from {url}: {detail}")

        return response.json()

    raise RuntimeError(f"Request to {url} failed after {max_retries} attempts: {last_exc}")


def create_gemini_embeddings(
    chunks: list[dict],
    api_key: str,
    model: str = DEFAULT_GEMINI_EMBED_MODEL,
    batch_size: int = 32,
    timeout: int = 120,
) -> list[list[float]]:
    """Create RETRIEVAL_DOCUMENT embeddings via Gemini `batchEmbedContents`."""
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your environment or a local '.env' file "
            "(or pass --provider ollama to use local Ollama instead)."
        )

    endpoint = f"{GEMINI_API_BASE}/models/{model}:batchEmbedContents"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    # Gemini batchEmbedContents supports up to 100 items per call
    effective_batch = min(batch_size, 100)
    all_embeddings: list[list[float]] = []

    for start_idx in range(0, len(chunks), effective_batch):
        batch = chunks[start_idx : start_idx + effective_batch]
        req_items = []
        for c in batch:
            item = {
                "model": f"models/{model}",
                "content": {"parts": [{"text": c["text"]}]},
                "taskType": "RETRIEVAL_DOCUMENT",
            }
            if c.get("title"):
                item["title"] = str(c["title"])
            req_items.append(item)

        data = _post_with_retry(endpoint, headers=headers, payload={"requests": req_items}, timeout=timeout)
        raw_embeddings = data.get("embeddings")
        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(batch):
            raise RuntimeError(
                f"Unexpected Gemini response: expected {len(batch)} embeddings, "
                f"got {len(raw_embeddings) if isinstance(raw_embeddings, list) else type(raw_embeddings).__name__}."
            )
        for item in raw_embeddings:
            values = item.get("values")
            if not isinstance(values, list):
                raise RuntimeError("Unexpected Gemini embedding item (missing 'values').")
            all_embeddings.append(values)

    return all_embeddings


def create_ollama_embeddings(
    text_list: list[str],
    ollama_url: str,
    model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    batch_size: int = 32,
    timeout: int = 120,
) -> list[list[float]]:
    """Create embeddings via local Ollama `/api/embed` in batches."""
    import requests

    endpoint = f"{ollama_url.rstrip('/')}/api/embed"
    all_embeddings: list[list[float]] = []

    for start_idx in range(0, len(text_list), batch_size):
        batch = text_list[start_idx : start_idx + batch_size]
        try:
            response = requests.post(
                endpoint,
                json={"model": model, "input": batch},
                timeout=timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Failed to get embeddings from Ollama at {endpoint} "
                f"(model='{model}'). Is Ollama running and is '{model}' pulled? Details: {exc}"
            ) from exc

        data = response.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise RuntimeError(
                f"Unexpected Ollama response: expected {len(batch)} embeddings, "
                f"got {type(embeddings).__name__} of length "
                f"{len(embeddings) if isinstance(embeddings, list) else 'N/A'}."
            )
        all_embeddings.extend(embeddings)

    return all_embeddings


def build_embeddings_file(
    jsons_dir: Path,
    output_path: Path,
    provider: str,
    embed_model: str,
    ollama_url: str,
    target_duration: float,
    overlap_duration: float,
    batch_size: int,
) -> int:
    """Read all transcript JSONs, merge chunks, compute embeddings, and write joblib DataFrame."""
    if not jsons_dir.exists():
        print(f"Error: Directory '{jsons_dir}' does not exist.", file=sys.stderr)
        return 1

    json_files = sorted(p for p in jsons_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json")
    if not json_files:
        print(f"Error: No .json files found in '{jsons_dir}'.", file=sys.stderr)
        return 1

    try:
        import joblib
        import pandas as pd
    except ImportError as exc:
        print(f"Error: Missing required dependency: {exc}. Run 'pip install -r requirements.txt'.", file=sys.stderr)
        return 1

    records: list[dict] = []
    chunk_id = 0
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    for json_path in json_files:
        with json_path.open("r", encoding="utf-8") as f:
            content = json.load(f)

        raw_chunks = content.get("chunks", [])
        chunks = merge_chunks(
            raw_chunks,
            target_duration=target_duration,
            overlap_duration=overlap_duration,
        )
        if not chunks:
            print(f"Skipping empty transcript: {json_path.name}")
            continue

        print(
            f"Creating {provider} embeddings ({embed_model}) for {json_path.name} "
            f"({len(raw_chunks)} raw segments -> {len(chunks)} merged chunks)..."
        )
        try:
            if provider == "gemini":
                embeddings = create_gemini_embeddings(
                    chunks,
                    api_key=api_key,
                    model=embed_model,
                    batch_size=batch_size,
                )
            else:
                embeddings = create_ollama_embeddings(
                    [c["text"] for c in chunks],
                    ollama_url=ollama_url,
                    model=embed_model,
                    batch_size=batch_size,
                )
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        for chunk, emb in zip(chunks, embeddings):
            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = emb
            chunk_id += 1
            records.append(chunk)

    if not records:
        print("Error: No chunks produced from JSON files; aborting without overwriting output.", file=sys.stderr)
        return 1

    df = pd.DataFrame.from_records(records)
    df.attrs["provider"] = provider
    df.attrs["embed_model"] = embed_model

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_path.parent, delete=False, suffix=".joblib.tmp") as tmp:
        tmp_path = Path(tmp.name)
    try:
        joblib.dump(df, tmp_path)
        tmp_path.replace(output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    print(f"Saved {len(df)} embedded chunks ({provider}:{embed_model}) -> {output_path}")
    return 0


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Preprocess JSON transcripts into embeddings.joblib.")
    parser.add_argument("--jsons-dir", type=Path, default=Path("jsons"))
    parser.add_argument("--output", type=Path, default=Path("embeddings.joblib"))
    parser.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        default=None,
        help="Embedding provider (auto-picks 'gemini' if GEMINI_API_KEY is set, else 'ollama').",
    )
    parser.add_argument(
        "--embed-model",
        default=None,
        help=f"Embedding model name (defaults: {DEFAULT_GEMINI_EMBED_MODEL} for gemini, {DEFAULT_OLLAMA_EMBED_MODEL} for ollama).",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=40.0,
        help="Target duration in seconds per merged chunk (0 disables merging). Default: 40",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=5.0,
        help="Overlap duration in seconds between consecutive chunks. Default: 5",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of chunks to send per embedding request. Default: 32",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        print("Error: --batch-size must be >= 1.", file=sys.stderr)
        return 1
    if args.overlap_seconds < 0:
        print("Error: --overlap-seconds must be >= 0.", file=sys.stderr)
        return 1

    provider = resolve_provider(args.provider)
    if args.embed_model:
        embed_model = args.embed_model
    elif provider == "gemini":
        embed_model = os.environ.get("GEMINI_EMBED_MODEL", DEFAULT_GEMINI_EMBED_MODEL)
    else:
        embed_model = os.environ.get("EMBED_MODEL", DEFAULT_OLLAMA_EMBED_MODEL)

    return build_embeddings_file(
        jsons_dir=args.jsons_dir,
        output_path=args.output,
        provider=provider,
        embed_model=embed_model,
        ollama_url=args.ollama_url,
        target_duration=args.chunk_seconds,
        overlap_duration=args.overlap_seconds,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    raise SystemExit(main())
