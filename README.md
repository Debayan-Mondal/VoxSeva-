# VoxSeva

**VoxSeva** is a voice-first, multilingual (English, Hindi, Bengali) **Agentic Browser** prototype that helps citizens fill complex government forms by speaking or typing naturally.

## Architecture
- **Frontend (`app.py`)**: Streamlit UI with custom high-contrast accessibility layout, `st.audio_input` (lightweight in-memory `SpeechRecognition` + Demo Mode text fallback), Gemini REST API intent/entity extraction (with multilingual regex/keyword fallback), and `edge-tts` / `gTTS` voice confirmation.
- **Backend (`backend.py`)**: FastAPI + async Playwright (headless Chromium only, lazy-loaded) that opens portals from `sites.json`, fills fields step-by-step without submitting, captures screenshots, and automatically serves local offline mock forms if demo portals are unreachable.
- **Routing (`sites.json`)**: Database-driven portal and CSS selector configuration. Adding a portal requires no code changes.

## One-Command Run (Docker)

```bash
docker compose up --build
```

Then open **http://localhost:3000** in your browser.

> No `.env` file or `GEMINI_API_KEY` is required to boot and demo VoxSeva. To optionally enable Gemini extraction, set `GEMINI_API_KEY` in your shell or `.env` (see `.env.example`).

### Run after cloning

```bash
git clone <your-repository-url>
cd VoxSeva-
cp .env.example .env
docker compose up --build
```

The `.env` file is optional. If Docker is unavailable, the app can be run directly:

```bash
python3 -m pip install -r requirements.txt
python3 -m playwright install chromium
chmod +x start.sh
./start.sh
```

Then open **http://localhost:8501**.

## GitHub Codespaces Storage Optimization
This project is optimized to stay well under Codespaces' 32 GB disk limit:
- Uses `python:3.11-slim` instead of the multi-GB Playwright Ubuntu base image.
- Avoids PyTorch/CUDA/Whisper and `ffmpeg` (~4–5 GB saved) by using in-memory `SpeechRecognition` + Demo Mode text fallback.
- Installs **Chromium only** (no Firefox/WebKit) in a single cleaned layer, with `.dockerignore`, capped logs, and `tmpfs` for `/tmp`.

If Codespaces already has leftover Docker images/cache from an earlier build, reclaim space first:
```bash
docker system prune -af --volumes
```

## Demo Flow
1. **Hindi / Hinglish (Pension):** Speak or type:
   `Mujhe pension chahiye, mera naam Rahul Sharma hai, mobile 9876543210`
2. **Confirm:** Review the read-back values and click **Yes, Fill Form**.
3. **Inspect:** View the live Playwright browser screenshot in the Yellow Box (auto-falls back to the local mock portal if offline).
4. **English (Grievance):**
   `I want to complain about a broken streetlight, my name is Anita Das, address 12 Park Street`
5. **Bengali:**
   `আমার বার্ধক্য ভাতা দরকার, নাম সুমন ঘোষ, মোবাইল 9830012345`
