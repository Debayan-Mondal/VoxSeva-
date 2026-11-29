# VoxSeva

**VoxSeva** is a voice-first, multilingual (English, Hindi, Bengali) **Agentic AI Citizen Assistant** powered by **LangChain**, **LangGraph**, **Gemini**, and **Playwright**.

## Architecture
- **LangGraph Workflow ([backend/graph.py](backend/graph.py))**: Stateful `StateGraph` with `MemorySaver` checkpointing (`understand_user_request` → `identify_service` → `inspect_website` → `analyse_form` → `determine_next_action` → `handle_correction` / `handle_checkbox` / `handle_dropdown` / `execute_form_action` → `prepare_review` → `await_user_confirmation` → `update_application_status`).
- **LangChain LLM & Tools ([backend/llm.py](backend/llm.py), [backend/tools.py](backend/tools.py))**: `ChatGoogleGenerativeAI` central reasoning engine with 18 modular tools for Playwright inspection, dropdown/checkbox handling, corrections, validation, review, and dual-confirmed submission (with deterministic fallback when `GEMINI_API_KEY` is unset).
- **Privacy & Vault ([backend/state.py](backend/state.py))**: Sensitive fields (Aadhaar, PAN, mobile, bank account, IFSC, OTP, password) are stored in an isolated in-memory vault—never in LangGraph checkpoints, chat history, or LLM prompts.
- **Playwright Automation ([backend/browser.py](backend/browser.py))**: Dynamic DOM/iframe form inspection, CAPTCHA gate detection, and automatic offline simulated portal fallback.
- **Voice-First Frontend ([app.py](app.py))**: Streamlit UI with `st.audio_input`, in-memory `SpeechRecognition`, `edge-tts`/`gTTS`, live captions, voice controls, secure manual inputs, and Review & Submit dashboard.

## One-Command Run (Docker)

```bash
docker compose up --build
```

Then open **http://localhost:3000** in your browser.

> No `.env` file or `GEMINI_API_KEY` is required to start VoxSeva. To enable Gemini LangChain reasoning, set `GEMINI_API_KEY` and optionally `LLM_MODEL` in your environment or `.env` (see `.env.example`).
