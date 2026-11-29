# VoxSeva

**VoxSeva** is a voice-first, multilingual (English, Hindi, Bengali) **Agentic Browser** prototype that helps citizens fill complex government forms by speaking or typing naturally.

## Architecture
- **Frontend (`app.py`)**: Streamlit UI with custom high-contrast accessibility layout, `st.audio_input` (lazy CPU Whisper STT + Demo Mode text fallback), Gemini LLM intent/entity extraction (with multilingual regex/keyword fallback), and `edge-tts` / `gTTS` voice confirmation.
- **Backend (`backend.py`)**: FastAPI + async Playwright (headless Chromium) that opens portals from `sites.json`, fills fields step-by-step without submitting, captures screenshots after every field, and automatically serves local offline mock forms if demo portals are unreachable.
- **Routing (`sites.json`)**: Database-driven portal and CSS selector configuration. Adding a portal requires no code changes.

## One-Command Run (Docker)

```bash
docker compose up --build
```

Then open **http://localhost:3000** in your browser.

> No `.env` file or `GEMINI_API_KEY` is required to boot and demo VoxSeva. To optionally enable Gemini extraction, set `GEMINI_API_KEY` in your shell or `.env` (see `.env.example`).

## Demo Flow
1. **Hindi / Hinglish (Pension):** Speak or type:
   `Mujhe pension chahiye, mera naam Rahul Sharma hai, mobile 9876543210`
2. **Confirm:** Review the read-back values and click **Yes, Fill Form**.
3. **Inspect:** View the live Playwright browser screenshot in the Yellow Box (auto-falls back to the local mock portal if offline).
4. **English (Grievance):**
   `I want to complain about a broken streetlight, my name is Anita Das, address 12 Park Street`
5. **Bengali:**
   `আমার বার্ধক্য ভাতা দরকার, নাম সুমন ঘোষ, মোবাইল 9830012345`
