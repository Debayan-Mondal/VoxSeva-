# VoxSeva

**VoxSeva** is a voice-first, multilingual (English, Hindi, Bengali) **Agentic AI Citizen Assistant** powered by **LangChain**, **LangGraph**, **Gemini**, and **Playwright**.

## Architecture
- **LangGraph Workflow ([backend/graph.py](backend/graph.py))**: Stateful `StateGraph` with `MemorySaver` checkpointing. It routes the LLM's structured intent to allow-listed tools, inspects the active portal, fills only user-provided values, and rescans after each answer—including secure, checkbox, and dropdown inputs—to discover newly revealed fields. Users can correct prior answers at any point before submission; validation and explicit confirmation gate the final review.
- **LangChain LLM & Tools ([backend/llm.py](backend/llm.py), [backend/tools.py](backend/tools.py))**: Gemini phrases every assistant reply as plain text using verified workflow facts; its system prompt limits it to helpful form-filling assistance. Deterministic logic still controls routing, validation, and confirmation. A valid `GEMINI_API_KEY` is required to generate replies; when Gemini is unavailable, VoxSeva reports the error instead of showing canned assistant text. Form progress sent to Gemini contains only field statuses, never entered values. When Chromium is unavailable, the local demo simulator tracks accepted values in memory and records only a completion marker for sensitive fields.
- **Privacy & Vault ([backend/state.py](backend/state.py))**: Sensitive fields (Aadhaar, PAN, mobile, bank account, IFSC, OTP, password) are stored in an isolated in-memory vault—never in LangGraph checkpoints, chat history, or LLM prompts.
- **Playwright Automation ([backend/browser.py](backend/browser.py))**: Form workflows are restricted to VoxSeva's local `/mock/{service}` demo portals; external site URLs are never opened for form inspection or filling.
- **Voice-First Frontend ([app.py](app.py))**: Streamlit UI with `st.audio_input`, in-memory `SpeechRecognition`, `edge-tts`/`gTTS`, live captions, voice controls, secure manual inputs, and Review & Submit dashboard.

## One-Command Run (Docker)

```bash
docker compose up --build
```

Then open **http://localhost:3000** in your browser.

> `FRONTEND_PORT` in `.env` controls the host port (default: `3000`), so Codespaces forwards the port configured for this workspace. No `.env` file or `GEMINI_API_KEY` is required to start VoxSeva. To enable Gemini LangChain reasoning, set `GEMINI_API_KEY` and optionally `LLM_MODEL` in your environment or `.env` (see `.env.example`).
