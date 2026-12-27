"""Query `embeddings.joblib` using Ollama embeddings and answer questions grounded in course videos."""

import argparse
import os
from pathlib import Path
import re
import sys

DEFAULT_MIN_SIMILARITY = 0.35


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


def build_prompt(query: str, chunks: list[dict]) -> str:
    """Build a grounded teaching-assistant prompt with pre-formatted HH:MM:SS timestamps."""
    formatted_chunks = []
    for idx, chunk in enumerate(chunks, start=1):
        start_ts = format_timestamp(chunk["start"])
        end_ts = format_timestamp(chunk["end"])
        formatted_chunks.append(
            f"[Excerpt {idx}] Video {chunk['number']} - {chunk['title']} "
            f"({start_ts} to {end_ts})\n"
            f"Transcript: {chunk['text']}"
        )

    context_block = "\n\n".join(formatted_chunks)
    return (
        "You are a helpful AI teaching assistant for the Sigma Web Development course.\n"
        "Answer the student's question directly in a clear, friendly, human way using ONLY "
        "the video excerpts below.\n"
        "For every point you make, state the exact video number, video title, and timestamp range "
        "(copy the HH:MM:SS timestamps exactly as given—do NOT mix timestamps between different videos).\n"
        "Do NOT mention internal excerpt labels or raw prompt instructions.\n"
        "If the excerpts do not actually answer the question, politely say you can only answer "
        "questions covered by the available course videos.\n\n"
        f"Video excerpts:\n{context_block}\n\n"
        f"Student question: {query}\n"
    )


def create_embedding(
    text_list: list[str],
    ollama_url: str,
    model: str,
    timeout: int = 60,
) -> list[list[float]]:
    """Generate embeddings using Ollama `/api/embed`."""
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


def inference(
    prompt: str,
    ollama_url: str,
    model: str,
    timeout: int = 180,
) -> str:
    """Generate a response from Ollama `/api/generate`."""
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
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> list[dict]:
    """Return top-k chunks ordered by cosine similarity, filtered by `min_similarity`."""
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    if df is None or len(df) == 0:
        return []

    matrix = np.vstack(df["embedding"].to_numpy())
    query_vec = np.asarray(question_embedding, dtype=float)
    if matrix.shape[1] != query_vec.shape[0]:
        raise ValueError(
            f"Embedding dimension mismatch: index has dim={matrix.shape[1]}, "
            f"query embedding has dim={query_vec.shape[0]}. "
            "Make sure you use the same --embed-model that built embeddings.joblib."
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
    ollama_url: str,
    embed_model: str,
    llm_model: str,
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

    try:
        question_embedding = create_embedding(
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
        print("Retrieved chunks:")
        for m in matches:
            print(
                f"  score={m['score']:.3f} | Video {m['number']} - {m['title']} "
                f"({format_timestamp(m['start'])}-{format_timestamp(m['end'])})"
            )
        print()

    prompt = build_prompt(query, matches)
    Path("prompt.txt").write_text(prompt, encoding="utf-8")

    try:
        answer = inference(prompt, ollama_url=ollama_url, model=llm_model)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(answer)
    Path("response.txt").write_text(answer, encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask a question against the course RAG index.")
    parser.add_argument("--query", help="Question to ask (prompts interactively if omitted).")
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings.joblib"))
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
    )
    parser.add_argument(
        "--embed-model",
        default=os.environ.get("EMBED_MODEL", "bge-m3"),
    )
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("LLM_MODEL", "deepseek-r1:1.5b"),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument("--debug", action="store_true", help="Print retrieved chunks and similarity scores.")
    args = parser.parse_args()

    if args.top_k < 1:
        print("Error: --top-k must be >= 1.", file=sys.stderr)
        return 1

    query = args.query if args.query is not None else input("Ask a Question: ")
    return answer_question(
        query=query,
        embeddings_path=args.embeddings,
        ollama_url=args.ollama_url,
        embed_model=args.embed_model,
        llm_model=args.llm_model,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
        debug=args.debug,
    )


if __name__ == "__main__":
    raise SystemExit(main())