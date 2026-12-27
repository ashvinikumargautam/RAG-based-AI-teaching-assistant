"""Convert course video files in `videos/` to MP3 files in `audios/`."""

from pathlib import Path
import argparse
import re
import shutil
import subprocess
import sys

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}


def parse_video_filename(filename: str) -> tuple[str, str]:
    """Extract (tutorial_number, title) from a video filename.

    Supports the Sigma Web Development naming format, e.g.:
      'SEO and Core Web Vitals in HTML ｜ Sigma Web Development Course - Tutorial #6 [CyRlWlaJnTY].webm'
    and falls back cleanly to ('', stem) for other filenames.
    """
    stem = Path(filename).stem
    # Match "... #<number> [<id>]" or "... #<number>"
    num_match = re.search(r"#(\d+)", stem)
    tutorial_number = str(int(num_match.group(1))) if num_match else ""

    # Split on fullwidth vertical bar (U+FF5C) or ASCII pipe
    if " ｜ " in stem:
        title = stem.split(" ｜ ", 1)[0].strip()
    elif " | " in stem:
        title = stem.split(" | ", 1)[0].strip()
    else:
        # Remove trailing [video_id] if present
        title = re.sub(r"\s*\[[^\]]+\]\s*$", "", stem).strip()

    # Replace path separators or underscores in title only where unsafe for paths
    title = re.sub(r'[<>:"/\\|?*]', "_", title).strip()
    return tutorial_number, title


def convert_videos(videos_dir: Path, audios_dir: Path, force: bool = False) -> int:
    """Convert all supported video files in `videos_dir` into MP3 files in `audios_dir`."""
    if not shutil.which("ffmpeg"):
        print("Error: 'ffmpeg' is not installed or not on PATH.", file=sys.stderr)
        return 1

    if not videos_dir.exists():
        print(
            f"Error: Input directory '{videos_dir}' does not exist. "
            "Create it and place your video files inside.",
            file=sys.stderr,
        )
        return 1

    audios_dir.mkdir(parents=True, exist_ok=True)

    video_files = sorted(
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not video_files:
        print(f"No video files found in '{videos_dir}'.")
        return 0

    failures = 0
    for video_path in video_files:
        tutorial_number, title = parse_video_filename(video_path.name)
        out_name = f"{tutorial_number}_{title}.mp3" if tutorial_number else f"{title}.mp3"
        out_path = audios_dir / out_name

        if out_path.exists() and not force:
            print(f"Skipping existing file: {out_path}")
            continue

        print(f"Converting [{tutorial_number or '?'}] {title} -> {out_path}")
        cmd = ["ffmpeg", "-y" if force else "-n", "-i", str(video_path), str(out_path)]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            print(f"Error converting '{video_path.name}': ffmpeg exited with code {exc.returncode}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert video files to MP3.")
    parser.add_argument("--videos-dir", type=Path, default=Path("videos"))
    parser.add_argument("--audios-dir", type=Path, default=Path("audios"))
    parser.add_argument("--force", action="store_true", help="Overwrite existing MP3 files.")
    args = parser.parse_args()
    return convert_videos(args.videos_dir, args.audios_dir, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())