"""Build merged, overlapping transcript chunks and store Ollama embeddings in `embeddings.joblib`."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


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
    target_duration: float = 35.0,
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


def create_embeddings(
    text_list: list[str],
    ollama_url: str,
    model: str,
    batch_size: int = 32,
    timeout: int = 120,
) -> list[list[float]]:
    """Create embeddings via Ollama `/api/embed` in batches."""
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
    ollama_url: str,
    model: str,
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
            f"Creating embeddings for {json_path.name} "
            f"({len(raw_chunks)} raw segments -> {len(chunks)} merged chunks)..."
        )
        try:
            embeddings = create_embeddings(
                [c["text"] for c in chunks],
                ollama_url=ollama_url,
                model=model,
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_path.parent, delete=False, suffix=".joblib.tmp") as tmp:
        tmp_path = Path(tmp.name)
    try:
        joblib.dump(df, tmp_path)
        tmp_path.replace(output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    print(f"Saved {len(df)} embedded chunks -> {output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess JSON transcripts into embeddings.joblib.")
    parser.add_argument("--jsons-dir", type=Path, default=Path("jsons"))
    parser.add_argument("--output", type=Path, default=Path("embeddings.joblib"))
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
    )
    parser.add_argument(
        "--embed-model",
        default=os.environ.get("EMBED_MODEL", "bge-m3"),
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=35.0,
        help="Target duration in seconds per merged chunk (0 disables merging). Default: 35",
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
        help="Number of chunks to send per Ollama embed request. Default: 32",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        print("Error: --batch-size must be >= 1.", file=sys.stderr)
        return 1
    if args.overlap_seconds < 0:
        print("Error: --overlap-seconds must be >= 0.", file=sys.stderr)
        return 1

    return build_embeddings_file(
        jsons_dir=args.jsons_dir,
        output_path=args.output,
        ollama_url=args.ollama_url,
        model=args.embed_model,
        target_duration=args.chunk_seconds,
        overlap_duration=args.overlap_seconds,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    raise SystemExit(main())
