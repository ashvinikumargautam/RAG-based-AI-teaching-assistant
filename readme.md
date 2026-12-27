# RAG-based AI Teaching Assistant

Ask questions about your course videos and get grounded answers with exact video numbers, titles, and `HH:MM:SS` timestamps.

## Prerequisites

- **Python 3.10+**
- **ffmpeg** (installed and available on `PATH`, required by `video_to_mp3.py` and Whisper)
- **Ollama** running locally on `http://localhost:11434`

Install Python dependencies and pull the required Ollama models:

```bash
pip install -r requirements.txt
ollama pull bge-m3
ollama pull deepseek-r1:1.5b
```

> **Tip:** Larger LLMs (e.g., `llama3.2`, `qwen2.5:7b`, or `deepseek-r1:7b`) give much more accurate citation grounding than `deepseek-r1:1.5b`. Pass `--llm-model <name>` or set the `LLM_MODEL` environment variable.

## Pipeline Usage

### Step 1 — Collect your videos
Place your video files (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, `.m4v`) inside a `videos/` folder.

### Step 2 — Convert videos to MP3
```bash
python video_to_mp3.py
```
Outputs MP3 files to `audios/`. Supports the Sigma Web Development naming format (`Title ｜ ... #6 [id].webm`) as well as standard filenames. Existing MP3s are skipped unless `--force` is passed.

### Step 3 — Transcribe/translate MP3s to JSON
```bash
python mp3_to_jsons.py
```
Outputs timestamped transcripts to `jsons/`. Uses Whisper `small` with `condition_on_previous_text=False` and consecutive-line deduplication to avoid repetition loops.

Useful flags:
```bash
python mp3_to_jsons.py --model base --language auto --task transcribe
```

### Step 4 — Merge chunks and build embeddings
```bash
python preprocess_json.py
```
Merges short subtitle segments into overlapping ~35-second context windows (with 5s overlap), deduplicates repeated lines, calls Ollama `bge-m3` in batches, and saves the result atomically to `embeddings.joblib`.

> **Important:** After updating to the new chunking logic, re-run `python preprocess_json.py` so `embeddings.joblib` is rebuilt with merged overlapping chunks instead of raw ~2.4-second fragments.

Useful flags:
```bash
python preprocess_json.py --chunk-seconds 35 --overlap-seconds 5 --batch-size 32
```

### Step 5 — Ask questions
```bash
python process_incoming.py
```
Or pass a question directly with debug retrieval output:
```bash
python process_incoming.py --query "What is SEO and Core Web Vitals?" --debug
```
Useful flags / environment variables:
- `--ollama-url` / `OLLAMA_URL` (default: `http://localhost:11434`)
- `--embed-model` / `EMBED_MODEL` (default: `bge-m3`)
- `--llm-model` / `LLM_MODEL` (default: `deepseek-r1:1.5b`)
- `--top-k` (default: `5`)
- `--min-similarity` (default: `0.35`)
- `--debug` (prints matched video chunks and cosine similarity scores)