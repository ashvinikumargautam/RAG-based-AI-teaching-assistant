# LectureLens — RAG-based AI Teaching Assistant

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-0F6B68?style=for-the-badge)](https://rag-based-ai-teaching-assistant-nji0.onrender.com/)
[![Agensi Skill](https://img.shields.io/badge/Agent%20Skill-Agensi.io-2563EB?style=for-the-badge)](https://www.agensi.io/creators/ashvini-kumar-gautam)

Ask questions about your course video lectures and get grounded answers with exact video numbers, titles, and `HH:MM:SS` timestamps.

- **Live Web App:** https://rag-based-ai-teaching-assistant-nji0.onrender.com/ *(first load on Render free tier may take ~30–50s to wake up)*
- **Published Agent Skill:** [Video Lecture Q&A with Exact Timestamps on Agensi.io](https://www.agensi.io/creators/ashvini-kumar-gautam) *(compatible with Claude Code, Cursor, Codex CLI, Gemini CLI)*

Includes both a **resume-ready Web App (zero server database)** and the **CLI ingestion pipeline** supporting **free-tier Gemini API** and **local Ollama**.

---

## Web App (Zero Database — Device-Only Storage)

All user data stays strictly on the visitor's device inside browser `localStorage`:
- Multiple saved chat threads (exportable as Markdown)
- Bookmarked timestamps & personal study notes (exportable as Markdown)
- **Video / Audio Upload** (`MP4`, `WEBM`, `MOV`, `MKV`, `MP3`, `WAV`, `M4A`, `OGG`, `FLAC`) — uses local `ffmpeg` + Whisper (≤200 MB) on your PC or free-tier Gemini multimodal transcription (≤20 MB) on cloud hosts, deleting temp files immediately
- Custom uploaded `.json` transcripts or pasted lecture notes
- Optional Bring-Your-Own **Gemini API key** (`X-Gemini-Api-Key` header, never saved on any server)

The stateless FastAPI backend serves the editorial Light/Dark UI with:
- **Semantic Gemini search** when a Gemini `embeddings.joblib` index and key are available
- **Fast pure-Python BM25 retrieval** fallback (works even on tiny 512 MB free-tier servers with zero ML dependencies)
- **Clickable inline timestamp citations** opening a slide-over Source & Full Transcript Inspector
- **Local excerpt preview mode** when no API key is configured

### Run the Web App Locally
```bash
pip install -r requirements-web.txt
python app.py
```
Open `http://localhost:8000` (API docs at `http://localhost:8000/docs`).
*(Add `GEMINI_API_KEY` to a local `.env` file or paste your key in the UI **Settings** modal for AI-synthesized answers.)*

### Deploy Free for a Live Resume Link

#### Option 1: Render (Recommended — Easiest Free Tier)
1. Push this repo to GitHub.
2. Go to [render.com](https://render.com) → **New** → **Blueprint** (or **Web Service**) and connect this repo.
3. Render automatically reads [render.yaml](render.yaml):
   - Build: `pip install -r requirements-web.txt`
   - Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - Plan: **Free**
4. *(Optional)* Add `GEMINI_API_KEY` in Render **Environment** variables (or let visitors bring their own free key in the app's **Settings** modal).
5. You'll get a public `https://<your-app>.onrender.com` link to put on your resume!

#### Option 2: Railway
Connect the repo on [railway.app](https://railway.app). It detects [Procfile](Procfile) automatically; set the install/build command to `pip install -r requirements-web.txt` and optionally add `GEMINI_API_KEY`.

#### Option 3: Vercel
Import the repo on [vercel.com](https://vercel.com). [vercel.json](vercel.json) and [api/index.py](api/index.py) handle routing. Set the install command to `pip install -r requirements-web.txt` (so `torch`/`whisper` aren't installed in serverless).

---

## CLI Pipeline Prerequisites

- **Python 3.10+**
- **ffmpeg** (installed and available on `PATH`, required by `video_to_mp3.py` and Whisper)
- Either:
  - A free **Gemini API key** from [Google AI Studio](https://aistudio.google.com/api-keys) *(recommended)*, **or**
  - **Ollama** running locally on `http://localhost:11434` (`ollama pull bge-m3 && ollama pull deepseek-r1:1.5b`)

Install full CLI dependencies (includes Whisper & PyTorch):

```bash
pip install -r requirements.txt
```

## Configure Free-Tier Gemini API

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_EMBED_MODEL=gemini-embedding-001
GEMINI_LLM_MODEL=gemini-3.5-flash-lite
```

> **Security:** `.env` is already listed in `.gitignore`. Never hardcode or commit your API key.

### Default Free-Tier Gemini Models
| Stage | Model | Notes |
| --- | --- | --- |
| Embeddings | `gemini-embedding-001` | `RETRIEVAL_DOCUMENT` (with title) for indexing, `RETRIEVAL_QUERY` for search |
| Answer generation | `gemini-3.5-flash-lite` | Fast free-tier model (also supports `gemini-3.8-flash` via `--llm-model gemini-3.8-flash`) |

## CLI Pipeline Usage

### Step 1 — Collect your videos
Place video files (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, `.m4v`) in `videos/`.

### Step 2 — Convert videos to MP3
```bash
python video_to_mp3.py
```

### Step 3 — Transcribe/translate MP3s to JSON
```bash
python mp3_to_jsons.py
```
Runs Whisper locally (`--model small` with `condition_on_previous_text=False` and consecutive-line deduplication).

### Step 4 — Merge chunks and build embeddings
```bash
python preprocess_json.py
```
Merges short subtitle segments into overlapping ~40-second context windows (with 5s overlap) so the included 3 lectures fit inside Gemini Free Tier's 100-items/minute quota in one pass, with smart `retryDelay` backoff for larger libraries.

### Step 5 — Ask questions in the terminal
```bash
python process_incoming.py --query "What is SEO and Core Web Vitals?" --debug
```

Useful flags:
- `--provider gemini|ollama` (auto-detects `gemini` when `GEMINI_API_KEY` is set)
- `--embed-provider gemini|ollama` and `--llm-provider gemini|ollama`
- `--llm-model gemini-3.8-flash`
- `--top-k 5` / `--min-similarity 0.45` / `--debug`