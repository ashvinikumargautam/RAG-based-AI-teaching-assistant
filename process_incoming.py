"""Query `embeddings.joblib` and answer questions grounded in course videos.

Supports free-tier Gemini models (`gemini-embedding-001` + `gemini-3.5-flash-lite`)
as well as local Ollama (`bge-m3` + `deepseek-r1:1.5b`).
"""

import argparse
import os
from pathlib import Path
import re
import sys
import time

DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_EMBED_MODEL = "bge-m3"
DEFAULT_OLLAMA_LLM_MODEL = "deepseek-r1:1.5b"
DEFAULT_GEMINI_MIN_SIMILARITY = 0.45
DEFAULT_OLLAMA_MIN_SIMILARITY = 0.35
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

SYSTEM_INSTRUCTION = (
    "You are a helpful AI teaching assistant for the Sigma Web Development course. "
    "Answer the student's question directly in a clear, friendly, human way using ONLY "
    "the provided video excerpts. "
    "For every point you make, state the exact video number, video title, and timestamp range "
    "(copy the HH:MM:SS timestamps verbatim—do NOT mix timestamps between different videos). "
    "Do NOT mention internal excerpt labels or prompt instructions. "
    "If the excerpts do not actually answer the question, politely say you can only answer "
    "questions covered by the available course videos."
)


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


def format_timestamp(seconds: float) -> str:
    """Convert numeric seconds into HH:MM:SS format."""
    total_seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def clean_llm_response(text: str) -> str:
    """Strip DeepSeek-R1 <think>...</think> reasoning blocks if present."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL)
    return cleaned.strip()


def format_context_block(chunks: list[dict]) -> str:
    """Format retrieved chunks with pre-computed HH:MM:SS timestamps."""
    formatted_chunks = []
    for idx, chunk in enumerate(chunks, start=1):
        start_ts = format_timestamp(chunk["start"])
        end_ts = format_timestamp(chunk["end"])
        formatted_chunks.append(
            f"[Excerpt {idx}] Video {chunk['number']} - {chunk['title']} "
            f"({start_ts} to {end_ts})\n"
            f"Transcript: {chunk['text']}"
        )
    return "\n\n".join(formatted_chunks)


def build_user_message(query: str, chunks: list[dict]) -> str:
    """Build the user message containing video excerpts and the student question."""
    context_block = format_context_block(chunks)
    return f"Video excerpts:\n{context_block}\n\nStudent question: {query}"


def build_prompt(query: str, chunks: list[dict]) -> str:
    """Build a single combined prompt (for Ollama /api/generate and prompt.txt logging)."""
    return f"{SYSTEM_INSTRUCTION}\n\n{build_user_message(query, chunks)}\n"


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


def _post_with_retry(url: str, headers: dict, payload: dict, timeout: int, max_retries: int = 4) -> dict:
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
                f"Waiting {int(wait_seconds + 0.999)}s before retry {attempt + 1}/{max_retries - 1}..."
            )
            time.sleep(wait_seconds)
            continue

        if not response.ok:
            # Never print headers or API keys in errors
            try:
                detail = response.json().get("error", {}).get("message", response.text[:300])
            except Exception:
                detail = response.text[:300]
            raise RuntimeError(f"API error HTTP {response.status_code} from {url}: {detail}")

        return response.json()

    raise RuntimeError(f"Request to {url} failed after {max_retries} attempts: {last_exc}")


def create_gemini_embedding(
    text: str,
    api_key: str,
    model: str = DEFAULT_GEMINI_EMBED_MODEL,
    timeout: int = 60,
) -> list[float]:
    """Generate a RETRIEVAL_QUERY embedding via Gemini `embedContent`."""
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your environment or a local '.env' file "
            "(or pass --provider ollama to use local Ollama)."
        )

    endpoint = f"{GEMINI_API_BASE}/models/{model}:embedContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": text}]},
        "taskType": "RETRIEVAL_QUERY",
    }
    data = _post_with_retry(endpoint, headers=headers, payload=payload, timeout=timeout)
    values = data.get("embedding", {}).get("values")
    if not isinstance(values, list):
        raise RuntimeError("Unexpected response format from Gemini embedContent (missing 'embedding.values').")
    return values


def create_ollama_embedding(
    text_list: list[str],
    ollama_url: str,
    model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    timeout: int = 60,
) -> list[list[float]]:
    """Generate embeddings using local Ollama `/api/embed`."""
    import requests

    endpoint = f"{ollama_url.rstrip('/')}/api/embed"
    try:
        response = requests.post(
            endpoint,
            json={"model": model, "input": text_list},
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to get embeddings from Ollama at {endpoint} "
            f"(model='{model}'). Is Ollama running and is '{model}' pulled? Details: {exc}"
        ) from exc

    embeddings = response.json().get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(text_list):
        raise RuntimeError("Unexpected response format from Ollama /api/embed.")
    return embeddings


def extract_gemini_text(data: dict) -> str:
    """Extract non-thought response text from a Gemini `generateContent` JSON payload."""
    candidates = data.get("candidates")
    if not candidates:
        block_reason = data.get("promptFeedback", {}).get("blockReason")
        if block_reason:
            raise RuntimeError(f"Gemini blocked the prompt (reason: {block_reason}).")
        raise RuntimeError("Gemini returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text_parts = [
        str(part["text"])
        for part in parts
        if isinstance(part, dict) and not part.get("thought") and "text" in part
    ]
    result = "".join(text_parts).strip()
    if not result:
        finish_reason = candidates[0].get("finishReason", "unknown")
        raise RuntimeError(f"Gemini returned an empty answer (finishReason: {finish_reason}).")
    return result


def gemini_inference(
    user_message: str,
    api_key: str,
    model: str = DEFAULT_GEMINI_LLM_MODEL,
    timeout: int = 120,
) -> str:
    """Generate an answer using Gemini `generateContent` with `systemInstruction`."""
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your environment or a local '.env' file "
            "(or pass --provider ollama to use local Ollama)."
        )

    endpoint = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    # Omit deprecated sampling params (temperature, topP, topK) for Gemini 3.5+ compatibility
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": user_message}]}],
    }
    data = _post_with_retry(endpoint, headers=headers, payload=payload, timeout=timeout)
    return extract_gemini_text(data)


def ollama_inference(
    prompt: str,
    ollama_url: str,
    model: str = DEFAULT_OLLAMA_LLM_MODEL,
    timeout: int = 180,
) -> str:
    """Generate a response from local Ollama `/api/generate`."""
    import requests

    endpoint = f"{ollama_url.rstrip('/')}/api/generate"
    try:
        response = requests.post(
            endpoint,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to generate answer from Ollama at {endpoint} "
            f"(model='{model}'). Is Ollama running and is '{model}' pulled? Details: {exc}"
        ) from exc

    raw_response = response.json().get("response")
    if raw_response is None:
        raise RuntimeError("Unexpected response format from Ollama /api/generate (missing 'response').")
    return clean_llm_response(raw_response)


def retrieve_chunks(
    df,
    question_embedding: list[float],
    top_k: int = 5,
    min_similarity: float = DEFAULT_GEMINI_MIN_SIMILARITY,
) -> list[dict]:
    """Return top-k chunks ordered by cosine similarity, filtered by `min_similarity`."""
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    if df is None or len(df) == 0:
        return []

    matrix = np.vstack(df["embedding"].to_numpy())
    query_vec = np.asarray(question_embedding, dtype=float)
    if matrix.shape[1] != query_vec.shape[0]:
        indexed_model = getattr(df, "attrs", {}).get("embed_model", "unknown")
        raise ValueError(
            f"Embedding dimension mismatch: index has dim={matrix.shape[1]} "
            f"(model={indexed_model}), query embedding has dim={query_vec.shape[0]}. "
            "Rebuild embeddings with the matching provider/model (e.g. 'python preprocess_json.py --provider gemini')."
        )

    similarities = cosine_similarity(matrix, [query_vec]).flatten()
    top_indices = similarities.argsort()[::-1][:top_k]
    selected = df.iloc[top_indices]

    results: list[dict] = []
    for idx, (_, row) in zip(top_indices, selected.iterrows()):
        score = float(similarities[idx])
        if score < min_similarity:
            continue
        results.append({
            "number": str(row["number"]),
            "title": str(row["title"]),
            "start": float(row["start"]),
            "end": float(row["end"]),
            "text": str(row["text"]),
            "score": score,
        })
    return results


def answer_question(
    query: str,
    embeddings_path: Path,
    embed_provider: str,
    llm_provider: str,
    embed_model: str,
    llm_model: str,
    ollama_url: str,
    top_k: int,
    min_similarity: float,
    debug: bool = False,
) -> int:
    """Run retrieval and LLM generation for a single user question."""
    query = query.strip()
    if not query:
        print("Please enter a non-empty question.", file=sys.stderr)
        return 1

    if not embeddings_path.exists():
        print(
            f"Error: Embeddings file '{embeddings_path}' not found. "
            "Run 'python preprocess_json.py' first.",
            file=sys.stderr,
        )
        return 1

    try:
        import joblib
    except ImportError as exc:
        print(f"Error: Missing required dependency: {exc}. Run 'pip install -r requirements.txt'.", file=sys.stderr)
        return 1

    try:
        df = joblib.load(embeddings_path)
    except Exception as exc:
        print(f"Error loading '{embeddings_path}': {exc}", file=sys.stderr)
        return 1

    if len(df) == 0:
        print(f"Error: '{embeddings_path}' contains no chunks.", file=sys.stderr)
        return 1

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    try:
        if embed_provider == "gemini":
            question_embedding = create_gemini_embedding(
                query,
                api_key=api_key,
                model=embed_model,
            )
        else:
            question_embedding = create_ollama_embedding(
                [query],
                ollama_url=ollama_url,
                model=embed_model,
            )[0]

        matches = retrieve_chunks(
            df,
            question_embedding,
            top_k=top_k,
            min_similarity=min_similarity,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not matches:
        print(
            "I can only answer questions related to the available course videos, "
            "and I couldn't find a relevant section for that question."
        )
        return 0

    if debug:
        print(f"Provider: embed={embed_provider}:{embed_model}, llm={llm_provider}:{llm_model}")
        print("Retrieved chunks:")
        for m in matches:
            print(
                f"  score={m['score']:.3f} | Video {m['number']} - {m['title']} "
                f"({format_timestamp(m['start'])}-{format_timestamp(m['end'])})"
            )
        print()

    combined_prompt = build_prompt(query, matches)
    Path("prompt.txt").write_text(combined_prompt, encoding="utf-8")

    try:
        if llm_provider == "gemini":
            user_message = build_user_message(query, matches)
            answer = gemini_inference(user_message, api_key=api_key, model=llm_model)
        else:
            answer = ollama_inference(combined_prompt, ollama_url=ollama_url, model=llm_model)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(answer)
    Path("response.txt").write_text(answer, encoding="utf-8")
    return 0


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ask a question against the course RAG index.")
    parser.add_argument("--query", help="Question to ask (prompts interactively if omitted).")
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings.joblib"))
    parser.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        default=None,
        help="Provider for both embeddings and LLM (auto-picks 'gemini' if GEMINI_API_KEY is set, else 'ollama').",
    )
    parser.add_argument("--embed-provider", choices=["gemini", "ollama"], default=None)
    parser.add_argument("--llm-provider", choices=["gemini", "ollama"], default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help=f"Minimum cosine similarity (defaults: {DEFAULT_GEMINI_MIN_SIMILARITY} for gemini, {DEFAULT_OLLAMA_MIN_SIMILARITY} for ollama).",
    )
    parser.add_argument("--debug", action="store_true", help="Print retrieved chunks and similarity scores.")
    args = parser.parse_args()

    if args.top_k < 1:
        print("Error: --top-k must be >= 1.", file=sys.stderr)
        return 1

    default_provider = resolve_provider(args.provider)
    embed_provider = args.embed_provider or default_provider
    llm_provider = args.llm_provider or default_provider

    if args.embed_model:
        embed_model = args.embed_model
    elif embed_provider == "gemini":
        embed_model = os.environ.get("GEMINI_EMBED_MODEL", DEFAULT_GEMINI_EMBED_MODEL)
    else:
        embed_model = os.environ.get("EMBED_MODEL", DEFAULT_OLLAMA_EMBED_MODEL)

    if args.llm_model:
        llm_model = args.llm_model
    elif llm_provider == "gemini":
        llm_model = os.environ.get("GEMINI_LLM_MODEL", DEFAULT_GEMINI_LLM_MODEL)
    else:
        llm_model = os.environ.get("LLM_MODEL", DEFAULT_OLLAMA_LLM_MODEL)

    if args.min_similarity is not None:
        min_similarity = args.min_similarity
    else:
        min_similarity = (
            DEFAULT_GEMINI_MIN_SIMILARITY
            if embed_provider == "gemini"
            else DEFAULT_OLLAMA_MIN_SIMILARITY
        )

    query = args.query if args.query is not None else input("Ask a Question: ")
    return answer_question(
        query=query,
        embeddings_path=args.embeddings,
        embed_provider=embed_provider,
        llm_provider=llm_provider,
        embed_model=embed_model,
        llm_model=llm_model,
        ollama_url=args.ollama_url,
        top_k=args.top_k,
        min_similarity=min_similarity,
        debug=args.debug,
    )


if __name__ == "__main__":
    raise SystemExit(main())