"""Transcribe/translate audio files in `audios/` into timestamped JSON files in `jsons/`."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm"}


def parse_audio_filename(filename: str) -> tuple[str, str] | None:
    """Parse '<number>_<title>.<ext>' into (normalized_number, title).

    Leading zeros in numeric prefixes are stripped (e.g. '02_Intro.mp3' -> ('2', 'Intro'))
    so filenames match existing JSON naming and avoid duplicates.
    Returns None if the filename does not contain an underscore prefix.
    """
    stem = Path(filename).stem
    if "_" not in stem:
        return None
    raw_number, title = stem.split("_", 1)
    raw_number = raw_number.strip()
    title = title.strip()
    if not raw_number or not title:
        return None
    number = str(int(raw_number)) if raw_number.isdigit() else raw_number
    return number, title


def deduplicate_segments(segments: list[dict], number: str, title: str) -> list[dict]:
    """Build clean segment dicts, removing empty texts and consecutive Whisper repeat loops."""
    chunks: list[dict] = []
    prev_text = ""
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        if text.lower() == prev_text.lower():
            # Extend previous chunk's end timestamp instead of duplicating the repeated line
            chunks[-1]["end"] = round(float(seg["end"]), 2)
            continue
        start = round(float(seg["start"]), 2)
        end = max(start, round(float(seg["end"]), 2))
        chunks.append({
            "number": number,
            "title": title,
            "start": start,
            "end": end,
            "text": text,
        })
        prev_text = text
    return chunks


def transcribe_audios(
    audios_dir: Path,
    jsons_dir: Path,
    model_name: str = "small",
    language: str | None = "hi",
    task: str = "translate",
    force: bool = False,
) -> int:
    """Transcribe all numbered audio files in `audios_dir` to JSON in `jsons_dir`."""
    if not audios_dir.exists():
        print(f"Error: Input directory '{audios_dir}' does not exist.", file=sys.stderr)
        return 1

    audio_files = sorted(
        p for p in audios_dir.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    targets: list[tuple[Path, str, str, Path]] = []
    for audio_path in audio_files:
        parsed = parse_audio_filename(audio_path.name)
        if parsed is None:
            print(f"Skipping unnumbered audio file: {audio_path.name}")
            continue
        number, title = parsed
        out_path = jsons_dir / f"{number}_{title}{audio_path.suffix}.json"
        if out_path.exists() and not force:
            print(f"Skipping existing transcript: {out_path}")
            continue
        targets.append((audio_path, number, title, out_path))

    if not targets:
        print("No new audio files to transcribe.")
        return 0

    try:
        import whisper
    except ImportError as exc:
        print(f"Error: Could not import openai-whisper: {exc}", file=sys.stderr)
        return 1

    if not hasattr(whisper, "load_model"):
        print(
            "Error: The imported 'whisper' module has no 'load_model' function. "
            "Ensure no local folder named 'whisper/' shadows the 'openai-whisper' package.",
            file=sys.stderr,
        )
        return 1

    jsons_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading Whisper model '{model_name}'...")
    model = whisper.load_model(model_name)

    transcribe_kwargs = {
        "task": task,
        "word_timestamps": False,
        # Reduces Whisper repetition loops on silences and background music
        "condition_on_previous_text": False,
    }
    if language and language.lower() != "auto":
        transcribe_kwargs["language"] = language

    for audio_path, number, title, out_path in targets:
        print(f"Transcribing [{number}] {title} ({audio_path.name})...")
        result = model.transcribe(audio=str(audio_path), **transcribe_kwargs)
        chunks = deduplicate_segments(result.get("segments", []), number, title)
        payload = {"chunks": chunks, "text": str(result.get("text", "")).strip()}
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(chunks)} chunks -> {out_path}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe audio files to JSON with Whisper.")
    parser.add_argument("--audios-dir", type=Path, default=Path("audios"))
    parser.add_argument("--jsons-dir", type=Path, default=Path("jsons"))
    parser.add_argument(
        "--model",
        default="small",
        help="Whisper model size (e.g. tiny, base, small, medium). Default: small",
    )
    parser.add_argument(
        "--language",
        default="hi",
        help="Source audio language code or 'auto' for auto-detect. Default: hi",
    )
    parser.add_argument(
        "--task",
        choices=["transcribe", "translate"],
        default="translate",
        help="Whisper task: 'translate' (to English) or 'transcribe'. Default: translate",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing JSON files.")
    args = parser.parse_args()
    return transcribe_audios(
        audios_dir=args.audios_dir,
        jsons_dir=args.jsons_dir,
        model_name=args.model,
        language=args.language,
        task=args.task,
        force=args.force,
    )


if __name__ == "__main__":
    raise SystemExit(main())