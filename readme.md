# RAG-based AI Teaching Assistant

Ask questions about your course videos and get grounded answers with exact video numbers, titles, and `HH:MM:SS` timestamps.

Supports **free-tier Gemini API** (recommended for much better accuracy and speed) as well as **local Ollama**.

## Prerequisites

- **Python 3.10+**
- **ffmpeg** (installed and available on `PATH`, required by `video_to_mp3.py` and Whisper)
- Either:
  - A free **Gemini API key** from [Google AI Studio](https://aistudio.google.com/api-keys) *(recommended)*, **or**
  - **Ollama** running locally on `http://localhost:11434` (`ollama pull bge-m3 && ollama pull deepseek-r1:1.5b`)

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Configure Free-Tier Gemini API (Recommended)

Copy `.env.example` to `.env` and set your API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_EMBED_MODEL=gemini-embedding-001
GEMINI_LLM_MODEL=gemini-3.5-flash-lite
```

> **Security:** `.env` is already listed in `.gitignore`. Never hardcode or commit your API key in code or share it publicly.

### Default Free-Tier Gemini Models
| Stage | Model | Notes |
| --- | --- | --- |
| Embeddings | `gemini-embedding-001` | Uses `RETRIEVAL_DOCUMENT` (with video title) when indexing and `RETRIEVAL_QUERY` when searching |
| Answer generation | `gemini-3.5-flash-lite` | Fast free-tier model (also supports `gemini-3.8-flash` via `--llm-model gemini-3.8-flash` for harder questions) |

Both scripts automatically use Gemini when `GEMINI_API_KEY` is set (in your environment or `.env`) and fall back to local Ollama otherwise. API keys are sent via the `x-goog-api-key` header with automatic retry/backoff on HTTP 429 rate limits.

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
Runs Whisper **locally** (no API quota needed) and saves timestamped transcripts to `jsons/`. Uses `--model small` with `condition_on_previous_text=False` and consecutive-line deduplication to avoid repetition loops.

Useful flags:
```bash
python mp3_to_jsons.py --model base --language auto --task transcribe
```

### Step 4 — Merge chunks and build embeddings
```bash
python preprocess_json.py
```
Merges short subtitle segments into overlapping ~35-second context windows (with 5s overlap), deduplicates repeated lines, generates embeddings in batches, and saves `embeddings.joblib` atomically.

> **Important:** Whenever you switch embedding providers (e.g. from Ollama `bge-m3` to Gemini `gemini-embedding-001`), re-run `python preprocess_json.py` so `embeddings.joblib` matches the query embedding model and dimensions.

Useful flags:
```bash
python preprocess_json.py --provider gemini --chunk-seconds 35 --overlap-seconds 5 --batch-size 32
python preprocess_json.py --provider ollama
```

### Step 5 — Ask questions
```bash
python process_incoming.py
```
Or pass a question directly with debug retrieval output:
```bash
python process_incoming.py --query "What is SEO and Core Web Vitals?" --debug
```

Useful flags:
- `--provider gemini|ollama` (auto-detects `gemini` when `GEMINI_API_KEY` is set)
- `--embed-provider gemini|ollama` and `--llm-provider gemini|ollama` (mix providers if desired)
- `--embed-model <model>` / `--llm-model <model>` (e.g. `--llm-model gemini-3.8-flash`)
- `--top-k` (default: `5`)
- `--min-similarity` (defaults: `0.45` for Gemini, `0.35` for Ollama)
- `--debug` (prints matched video chunks and cosine similarity scores)