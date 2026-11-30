import asyncio
import base64
import hashlib
import html
import io
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

import requests
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from assistant import redact_sensitive_from_text

SITES_PATH = Path(__file__).with_name("sites.json")
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MAX_AUDIO_BYTES = 10 * 1024 * 1024

LANGUAGES: dict[str, dict[str, Any]] = {
    "English": {
        "code": "en",
        "edge_voice": "en-IN-NeerjaNeural",
        "gtts_lang": "en",
        "portals_heading": "Connected Portals",
        "language_label": "Choose Language",
        "yellow_box_title": "Live Form Filling",
        "yellow_box_empty": "Speak or type a request below. VoxSeva's LangGraph agent will inspect the portal, analyse fields, and guide you step-by-step.",
        "mic_label": "Push-to-Talk (Speak in English or हिन्दी / Hinglish)",
        "chat_label": "Type your message",
        "chat_placeholder": "e.g. I want to apply for an old-age pension",
        "send_btn": "Send",
        "reset_btn": "New Application",
        "transcript_heading": "Live Captions & Agent",
        "heard_label": "Live Captions (You)",
        "reply_label": "VoxSeva Agent",
        "hints_heading": "Try Saying",
        "key_notice": "GEMINI_API_KEY is not set — LangGraph runs with deterministic local agent reasoning + KB/website retrieval.",
        "stt_unavailable": "Voice STT is unavailable or offline — text input is active.",
    },
    "हिन्दी": {
        "code": "hi",
        "edge_voice": "hi-IN-SwaraNeural",
        "gtts_lang": "hi",
        "portals_heading": "जुड़े हुए पोर्टल",
        "language_label": "भाषा चुनें",
        "yellow_box_title": "लाइव फ़ॉर्म भरना",
        "yellow_box_empty": "बोलकर या लिखकर बताएं कि आपको कौन सी सेवा चाहिए। VoxSeva पोर्टल का फ़ॉर्म स्वतः जांचेगा और मदद करेगा।",
        "mic_label": "पुश-टू-टॉक (हिन्दी / Hinglish या English में बोलें)",
        "chat_label": "अपना संदेश लिखें",
        "chat_placeholder": "जैसे: मुझे वृद्धावस्था पेंशन के लिए आवेदन करना है",
        "send_btn": "भेजें",
        "reset_btn": "नया आवेदन",
        "transcript_heading": "लाइव कैप्शन और एजेंट",
        "heard_label": "लाइव कैप्शन (आप)",
        "reply_label": "VoxSeva एजेंट",
        "hints_heading": "उदाहरण",
        "key_notice": "GEMINI_API_KEY सेट नहीं है — लोकल एजेंट और नॉलेज बेस सक्रिय है।",
        "stt_unavailable": "वॉइस STT उपलब्ध नहीं है — टेक्स्ट इनपुट सक्रिय है।",
    },
}


def load_sites_local() -> dict[str, Any]:
    if not SITES_PATH.exists():
        return {}
    try:
        with SITES_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def check_backend_health() -> tuple[bool, bool]:
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=1.5)
        if response.status_code == 200:
            health = response.json()
            return True, bool(health.get("browser_ready", False))
        return False, False
    except Exception:
        return False, False


def get_portals(backend_ready: bool) -> dict[str, Any]:
    if backend_ready:
        try:
            resp = requests.get(f"{BACKEND_URL}/sites", timeout=1.5)
            if resp.status_code == 200 and isinstance(resp.json(), dict):
                return resp.json()
        except Exception:
            pass
    return load_sites_local()


def transcribe_audio_bytes(audio_bytes: bytes, lang_cfg: dict[str, Any]) -> tuple[str | None, str | None]:
    """In-memory STT supporting English and Hindi (hi-IN) with low-confidence rejection."""
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return None, "Audio clip exceeds 10 MB limit"
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        candidates: list[tuple[str, float]] = []
        for locale in ("en-IN", "hi-IN"):
            raw_res = recognizer.recognize_google(audio_data, language=locale, show_all=True)
            if isinstance(raw_res, dict):
                for alt in raw_res.get("alternative", [])[:2]:
                    text = str(alt.get("transcript", "")).strip()
                    if text:
                        candidates.append((text, float(alt.get("confidence", 0.5))))
            elif isinstance(raw_res, str) and raw_res.strip():
                candidates.append((raw_res.strip(), 0.5))
        if candidates:
            best_text, best_conf = max(candidates, key=lambda item: item[1])
            if best_conf < 0.45:
                return None, "Low speech recognition confidence — please repeat clearly or type."
            return best_text, None
        return None, "Could not recognize speech clearly — please repeat."
    except Exception as exc:
        return None, str(exc)


def synthesize_tts(text: str, lang_cfg: dict[str, Any], slow: bool = False) -> bytes | None:
    clean = redact_sensitive_from_text(text).strip()
    if not clean:
        return None

    async def _edge_tts() -> bytes:
        import edge_tts

        communicate = edge_tts.Communicate(clean, lang_cfg["edge_voice"], rate="-22%" if slow else "+0%")
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    try:
        audio = asyncio.run(_edge_tts())
        if audio:
            return audio
    except Exception:
        pass

    try:
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text=clean, lang=lang_cfg["gtts_lang"], slow=slow).write_to_fp(buf)
        data = buf.getvalue()
        return data if data else None
    except Exception:
        return None


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "session_id": f"sess-{uuid.uuid4().hex[:10]}",
        "language": "English",
        "agent_state": None,
        "applications_history": [],
        "transcript": "",
        "reply_text": "",
        "reply_source": "",
        "audio_bytes": None,
        "last_screenshot": None,
        "used_fallback": False,
        "last_audio_hash": None,
        "stt_error": None,
        "speak_slowly": False,
        "live_captions": True,
        "document_consent": False,
        "is_submitting": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_agent_response(data: dict[str, Any], sites: dict[str, Any]) -> None:
    pref_lang = data.get("preferred_language") or st.session_state.language
    if pref_lang not in LANGUAGES:
        pref_lang = "हिन्दी" if pref_lang.lower() in ("hindi", "hi", "हिन्दी") else "English"
    st.session_state.language = pref_lang
    lang_cfg = LANGUAGES[pref_lang]
    st.session_state.agent_state = data
    msg = data.get("assistant_message", "")
    speech_txt = data.get("speech_text") or msg
    st.session_state.reply_text = msg
    st.session_state.reply_source = data.get("reply_source", "")
    st.session_state.last_screenshot = data.get("latest_screenshot")
    st.session_state.used_fallback = bool(data.get("used_fallback", False))
    st.session_state.audio_bytes = synthesize_tts(speech_txt, lang_cfg, slow=st.session_state.speak_slowly)

    svc = data.get("selected_service")
    if svc:
        svc_name = sites.get(svc, {}).get("name", svc)
        rec = {
            "application_id": data.get("application_id", "APP"),
            "service": svc_name,
            "state": data.get("application_state", "Started"),
            "reference_number": data.get("reference_number") or "—",
        }
        hist = st.session_state.applications_history
        for idx, item in enumerate(hist):
            if item["application_id"] == rec["application_id"]:
                hist[idx] = rec
                return
        hist.insert(0, rec)


def send_turn_to_backend(message: str, sites: dict[str, Any]) -> None:
    st.session_state.audio_bytes = None
    st.session_state.transcript = redact_sensitive_from_text(message.strip())
    try:
        resp = requests.post(
            f"{BACKEND_URL}/agent/turn",
            json={
                "session_id": st.session_state.session_id,
                "message": message.strip(),
                "language": st.session_state.language,
                "document_consent": bool(st.session_state.document_consent),
            },
            timeout=30,
        )
        if resp.status_code == 200:
            _apply_agent_response(resp.json(), sites)
        else:
            try:
                error = resp.json().get("detail") or resp.json().get("error")
            except ValueError:
                error = None
            st.session_state.reply_text = str(error or f"Backend returned status {resp.status_code}.")
    except Exception as exc:
        st.session_state.reply_text = f"Could not reach LangGraph backend: {exc}"


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --vox-ink: #14243a;
            --vox-muted: #607087;
            --vox-blue: #174a83;
            --vox-blue-soft: #edf4fb;
            --vox-teal: #087e78;
            --vox-border: #dce5ee;
        }
        .stApp { background: #f4f7fb; color: var(--vox-ink); }
        [data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1600px; padding-top: 1.25rem; padding-bottom: 2rem;
        }
        .vox-topnav {
            background: #fff; color: var(--vox-ink); padding: 14px 20px;
            border: 1px solid var(--vox-border); border-left: 5px solid var(--vox-blue);
            border-radius: 14px; margin-bottom: 18px; display: flex;
            justify-content: space-between; align-items: center; gap: 16px;
            box-shadow: 0 3px 12px rgba(27, 49, 75, .05);
        }
        .vox-brand { display: flex; align-items: center; gap: 12px; }
        .vox-brand-mark {
            display: grid; place-items: center; width: 42px; height: 42px;
            border-radius: 12px; background: var(--vox-blue); color: #fff;
            font-size: 18px; font-weight: 800;
        }
        .vox-topnav h1 { margin: 0; font-size: 23px; line-height: 1.2; font-weight: 750; color: var(--vox-ink); }
        .vox-topnav p { margin: 3px 0 0; font-size: 13px; color: var(--vox-muted); }
        .vox-header-meta { display: flex; align-items: center; justify-content: flex-end; gap: 10px; flex-wrap: wrap; }
        .vox-header-id { font-size: 13px; color: var(--vox-muted); text-align: right; }
        .vox-header-id strong { color: var(--vox-ink); }
        .vox-badge-ready, .vox-badge-starting, .vox-app-status {
            display: inline-block; padding: 5px 10px; border-radius: 999px;
            font-size: 12px; font-weight: 650; line-height: 1.25;
        }
        .vox-badge-ready { background: #e7f5ef; color: #176345; }
        .vox-badge-starting { background: #fff4df; color: #875616; }
        .vox-app-status { background: #edf3fa; color: #38536f; }
        .vox-app-status.submitted { background: #e7f5ef; color: #176345; }
        .vox-app-status.failed { background: #fff0ef; color: #9c3934; }
        .vox-section-title { color: var(--vox-ink); font-size: 1.08rem; font-weight: 700; margin: 0 0 .4rem; }
        .vox-caption { color: var(--vox-muted); font-size: .88rem; }
        .vox-chat-bubble {
            border: 1px solid var(--vox-border); border-radius: 12px;
            padding: 11px 13px; margin: 7px 0 12px; color: var(--vox-ink);
            background: #f5f8fc; overflow-wrap: anywhere; line-height: 1.5;
        }
        .vox-chat-bubble.user { background: var(--vox-blue-soft); border-color: #d6e5f4; }
        .vox-voice-callout {
            background: #eff8f7; border: 1px solid #cce8e4; border-radius: 12px;
            padding: 12px 14px; color: #155e59; margin-bottom: 10px;
        }
        .vox-status-dot { color: var(--vox-teal); font-weight: 800; }
        [data-testid="stAudioInput"] {
            border: 1px solid #bdd8e8 !important; border-radius: 12px !important;
            background: #f1f7fb !important; padding: 10px !important;
        }
        [data-testid="stAudioInput"] button {
            background: var(--vox-blue) !important; color: #fff !important;
            min-width: 48px; min-height: 48px;
        }
        [data-testid="stImage"] img { width: 100%; height: auto; object-fit: contain; }
        [data-testid="stProgress"] > div > div { background: var(--vox-teal); }
        .stButton > button, [data-testid="stFormSubmitButton"] > button {
            min-height: 42px; border-radius: 9px; font-weight: 600;
            border: 1px solid #cbd8e5; color: var(--vox-blue); background: #fff;
        }
        .stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
            border-color: var(--vox-blue); color: var(--vox-blue); background: var(--vox-blue-soft);
        }
        .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {
            border-color: var(--vox-blue); color: #fff; background: var(--vox-blue);
        }
        .stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
            border-color: #10385f; color: #fff; background: #10385f;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--vox-border); border-radius: 14px; background: #fff;
        }
        @media (min-width: 761px) and (max-width: 1050px) {
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                flex: 1 1 47% !important; min-width: 0;
            }
        }
        @media (max-width: 760px) {
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                flex: 1 1 100% !important; min-width: 0;
            }
        }
        @media (max-width: 760px) {
            [data-testid="stAppViewContainer"] .main .block-container {
                padding-left: 1rem; padding-right: 1rem; padding-top: .75rem;
            }
            .vox-topnav { align-items: flex-start; padding: 13px; flex-wrap: wrap; }
            .vox-header-meta { align-items: flex-end; justify-content: flex-start; }
            .vox-header-id { font-size: 11px; }
            .vox-topnav h1 { font-size: 20px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="VoxSeva - LangGraph Agentic Voice Assistant", layout="wide")
    init_session_state()
    inject_custom_css()

    backend_ready, browser_ready = check_backend_health()
    sites = get_portals(backend_ready)
    if st.session_state.language not in LANGUAGES:
        st.session_state.language = "English"
    lang_cfg = LANGUAGES[st.session_state.language]
    agent_state = st.session_state.agent_state or {}
    cur_app_state = agent_state.get("application_state", "Started")
    cur_app_id = agent_state.get("application_id", "New Session")

    badge_class = "vox-badge-ready" if backend_ready else "vox-badge-starting"
    badge_text = "● LangGraph connected" if backend_ready else "● Backend starting"
    status_class = "submitted" if cur_app_state == "Submitted" else "failed" if cur_app_state == "Failed" else ""
    st.markdown(
        f"""
        <div class="vox-topnav">
          <div class="vox-brand">
            <div class="vox-brand-mark" aria-hidden="true">V</div>
            <div>
              <h1>VoxSeva</h1>
              <p>Your AI-powered Citizen Service Assistant</p>
            </div>
          </div>
          <div class="vox-header-meta">
            <div class="vox-header-id">Application <strong>{html.escape(str(cur_app_id))}</strong><br>
              Status <span class="vox-app-status {status_class}">{html.escape(str(cur_app_state))}</span></div>
            <span class="{badge_class}">{badge_text}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not GEMINI_API_KEY:
        st.info(f"ℹ️ {lang_cfg['key_notice']}")

    left_col, center_col, right_col = st.columns([1.05, 2.0, 1.2], gap="medium")

    # LEFT PANEL
    with left_col:
        with st.container(border=True):
            selected_lang = st.selectbox(
                lang_cfg["language_label"],
                options=list(LANGUAGES.keys()),
                index=list(LANGUAGES.keys()).index(st.session_state.language),
            )
        if selected_lang != st.session_state.language:
            st.session_state.language = selected_lang
            st.rerun()

        with st.container(border=True):
            st.markdown(f'<div class="vox-section-title">🏛️ {lang_cfg["portals_heading"]}</div>', unsafe_allow_html=True)
            if sites:
                for key, info in sites.items():
                    with st.container(border=True):
                        st.markdown(f"**{info.get('name', key)}**")
                        st.caption(info.get("category", "Citizen services"))
                        st.caption(info.get("description", ""))
            else:
                st.caption("Government service portals will appear here when available.")

        schema = agent_state.get("detected_schema", [])
        required_fields = [
            field for field in schema
            if field.get("required") and field.get("input_type") != "file"
        ]
        if required_fields:
            missing_keys = set(agent_state.get("missing_fields", []))
            required_keys = {field.get("field_key") for field in required_fields}
            total = len(required_fields)
            done = max(0, total - len(required_keys.intersection(missing_keys)))
            with st.container(border=True):
                st.markdown('<div class="vox-section-title">Application Progress</div>', unsafe_allow_html=True)
                st.progress(done / total if total else 0.0, text=f"{done} of {total} required fields complete")
                st.caption(f"Current status: {cur_app_state}")
        else:
            with st.container(border=True):
                st.markdown('<div class="vox-section-title">Application Progress</div>', unsafe_allow_html=True)
                st.caption("Progress appears after you choose a service.")

        with st.container(border=True):
            st.markdown('<div class="vox-section-title">My Applications</div>', unsafe_allow_html=True)
            applications = st.session_state.applications_history[:5]
            paused_list = agent_state.get("paused_applications_summary", [])
            if not applications and not paused_list:
                st.caption("Your saved and submitted applications will appear here.")
            for rec in applications:
                with st.container(border=True):
                    st.markdown(f"**{rec['service']}**")
                    st.caption(f"ID: {rec['application_id']} · Ref: {rec['reference_number']}")
                    state_cls = "submitted" if rec["state"] == "Submitted" else "failed" if rec["state"] == "Failed" else ""
                    st.markdown(
                        f'<span class="vox-app-status {state_cls}">{html.escape(str(rec["state"]))}</span>',
                        unsafe_allow_html=True,
                    )
            if paused_list:
                st.markdown("**Paused applications**")
                for paused in paused_list:
                    st.caption(f"⏸ {paused['application_id']} · {paused['service']}")
                if st.button("Resume paused application", use_container_width=True):
                    send_turn_to_backend("resume my previous application", sites)
                    st.rerun()

    # CENTER PANEL
    with center_col:
        disc = agent_state.get("service_discovery_result")
        if disc:
            with st.container(border=True):
                st.markdown("#### Service information")
                st.markdown(f"### {disc.get('official_portal_name', 'Official Portal')}")
                if disc.get("responsible_department"):
                    st.write(f"**Department:** {disc['responsible_department']}")
                if disc.get("government_level"):
                    st.write(f"**Government level:** {disc['government_level']}")
                if disc.get("verification_status"):
                    st.caption(f"✓ {disc['verification_status']}")
                if disc.get("verified_official_url"):
                    st.markdown(f"**Official portal:** [{disc['verified_official_url']}]({disc['verified_official_url']})")
                if disc.get("official_helpline"):
                    st.write(f"**Helpline:** {disc['official_helpline']}")
                if disc.get("guidance"):
                    st.caption(disc["guidance"])

        with st.container(border=True):
            st.markdown('<div class="vox-section-title">🎙️ Voice Assistant</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="vox-voice-callout"><span class="vox-status-dot">●</span> '
                "Voice input ready · English and Hindi/Hinglish supported</div>",
                unsafe_allow_html=True,
            )
            audio_val = st.audio_input(lang_cfg["mic_label"])
            if audio_val is not None:
                raw_audio = audio_val.getvalue()
                audio_hash = hashlib.sha256(raw_audio).hexdigest()
                if audio_hash != st.session_state.last_audio_hash:
                    st.session_state.last_audio_hash = audio_hash
                    st.session_state.audio_bytes = None
                    with st.spinner("Transcribing your request..."):
                        transcript_text, err = transcribe_audio_bytes(raw_audio, lang_cfg)
                    if transcript_text:
                        st.session_state.stt_error = None
                        send_turn_to_backend(transcript_text, sites)
                        st.rerun()
                    else:
                        st.session_state.stt_error = err or "Empty transcript"

            if st.session_state.stt_error:
                st.warning(f"{lang_cfg['stt_unavailable']} ({st.session_state.stt_error})")

            with st.form("vox_chat_form", clear_on_submit=True):
                typed_text = st.text_input(lang_cfg["chat_label"], placeholder=lang_cfg["chat_placeholder"])
                c1, c2 = st.columns([3, 1])
                sent = c1.form_submit_button(lang_cfg["send_btn"], type="primary", use_container_width=True)
                reset = c2.form_submit_button(lang_cfg["reset_btn"], use_container_width=True)

            if sent and typed_text.strip():
                send_turn_to_backend(typed_text.strip(), sites)
                st.rerun()

            if reset:
                try:
                    requests.post(f"{BACKEND_URL}/reset", params={"session_id": st.session_state.session_id}, timeout=3)
                except Exception:
                    pass
                st.session_state.session_id = f"sess-{uuid.uuid4().hex[:10]}"
                st.session_state.agent_state = None
                st.session_state.last_screenshot = None
                st.session_state.transcript = ""
                st.session_state.reply_text = ""
                st.session_state.audio_bytes = None
                st.rerun()

            control1, control2, control3 = st.columns(3)
            if control1.button("⏹ Stop speaking", use_container_width=True):
                st.session_state.audio_bytes = None
                st.rerun()
            if control2.button("🔁 Repeat", use_container_width=True):
                send_turn_to_backend("repeat", sites)
                st.rerun()
            slow_label = "🐢 Normal speed" if st.session_state.speak_slowly else "🐢 Slow speech"
            if control3.button(slow_label, use_container_width=True):
                st.session_state.speak_slowly = not st.session_state.speak_slowly
                st.rerun()
            control4, control5 = st.columns(2)
            if control4.button("← Go back", use_container_width=True):
                send_turn_to_backend("go back", sites)
                st.rerun()
            if control5.button("Help", use_container_width=True):
                send_turn_to_backend("help", sites)
                st.rerun()

        with st.container(border=True):
            st.markdown(f'<div class="vox-section-title">🖥️ {lang_cfg["yellow_box_title"]}</div>', unsafe_allow_html=True)
            if st.session_state.used_fallback:
                browser_status, browser_class = "Offline mock portal", "vox-badge-starting"
            elif browser_ready and st.session_state.last_screenshot:
                browser_status, browser_class = "Browser active", "vox-badge-ready"
            elif browser_ready:
                browser_status, browser_class = "Browser ready", "vox-badge-ready"
            else:
                browser_status, browser_class = "Waiting for a browser session", "vox-badge-starting"
            st.markdown(
                f'<span class="{browser_class}">● {browser_status}</span>',
                unsafe_allow_html=True,
            )
            if st.session_state.last_screenshot:
                st.image(base64.b64decode(st.session_state.last_screenshot), use_container_width=True)
                if st.session_state.used_fallback:
                    st.caption("The live form is being handled by the offline demo fallback.")
            else:
                st.caption(lang_cfg["yellow_box_empty"])

        # Dynamic Backend-Driven Controls
        pending_type = agent_state.get("pending_input_type", "text")
        pending_fk = agent_state.get("pending_field_key")

        # 1. Sensitive Manual Input
        if pending_type == "sensitive" and pending_fk:
            with st.container(border=True):
                st.markdown(f"### 🔒 Secure Manual Entry: {pending_fk.replace('_', ' ').title()}")
                st.caption("Sensitive information is sent directly to the isolated vault and never exposed to chat history or the LLM.")
                with st.form("secure_sens_form"):
                    sens_val = st.text_input(
                        f"Enter {pending_fk.replace('_', ' ').title()}",
                        type="password" if pending_fk in ("aadhaar", "pan", "bank_account", "password", "otp") else "default",
                    )
                    save_sens = st.form_submit_button("Save Securely", type="primary")
                if save_sens:
                    r = requests.post(
                        f"{BACKEND_URL}/agent/sensitive",
                        json={"session_id": st.session_state.session_id, "field_key": pending_fk, "value": sens_val},
                        timeout=20,
                    )
                    if r.status_code == 200:
                        _apply_agent_response(r.json(), sites)
                        st.rerun()
                    else:
                        try:
                            error = r.json().get("detail") or r.json().get("error")
                        except ValueError:
                            error = None
                        st.error(error or f"Backend returned status {r.status_code}.")

        # 1.5. Spoken Email Confirmation + Manual Fallback
        elif pending_type == "email_confirm":
            cand = agent_state.get("pending_email_candidate", "")
            with st.container(border=True):
                st.markdown(f"### ✉ Confirm Email Address: `{cand}`")
                ec1, ec2 = st.columns(2)
                if ec1.button("Yes, Correct", type="primary", use_container_width=True):
                    send_turn_to_backend("Yes", sites)
                    st.rerun()
                if ec2.button("No, Re-enter", use_container_width=True):
                    send_turn_to_backend("No", sites)
                    st.rerun()

        # 2. Explicit Checkbox Confirmation (Yes/No)
        elif pending_type == "checkbox" and pending_fk:
            cb_info = agent_state.get("pending_checkbox") or {}
            with st.container(border=True):
                st.markdown(f"### ☑ Checkbox Confirmation: {cb_info.get('label', pending_fk)}")
                cb1, cb2 = st.columns(2)
                if cb1.button("Yes, Check It", type="primary", use_container_width=True):
                    r = requests.post(
                        f"{BACKEND_URL}/agent/checkbox",
                        json={"session_id": st.session_state.session_id, "field_key": pending_fk, "accepted": True},
                        timeout=20,
                    )
                    if r.status_code == 200:
                        _apply_agent_response(r.json(), sites)
                        st.rerun()
                    else:
                        st.error(r.json().get("detail", f"Backend returned status {r.status_code}."))
                if cb2.button("No, Leave Unchecked", use_container_width=True):
                    r = requests.post(
                        f"{BACKEND_URL}/agent/checkbox",
                        json={"session_id": st.session_state.session_id, "field_key": pending_fk, "accepted": False},
                        timeout=20,
                    )
                    if r.status_code == 200:
                        _apply_agent_response(r.json(), sites)
                        st.rerun()
                    else:
                        st.error(r.json().get("detail", f"Backend returned status {r.status_code}."))

        # 3. Dynamic Dropdown / Radio Selector
        elif pending_type in ("dropdown", "radio") and pending_fk:
            opts = agent_state.get("pending_options", [])
            if opts:
                with st.container(border=True):
                    st.markdown(f"### Select {pending_fk.replace('_', ' ').title()}")
                    chosen = st.selectbox("Available Options (from website)", options=opts)
                    if st.button("Confirm Selection", type="primary"):
                        r = requests.post(
                            f"{BACKEND_URL}/agent/dropdown",
                            json={"session_id": st.session_state.session_id, "field_key": pending_fk, "option": chosen},
                            timeout=20,
                        )
                        if r.status_code == 200:
                            _apply_agent_response(r.json(), sites)
                            st.rerun()
                        else:
                            st.error(r.json().get("detail", f"Backend returned status {r.status_code}."))

        # Document Upload Consent
        if any(f.get("input_type") == "file" for f in schema):
            st.session_state.document_consent = st.checkbox(
                "I consent to reviewing and attaching supporting documents manually.",
                value=st.session_state.document_consent,
            )

        # 4. Review & Dual-Gated Submit Screen
        if cur_app_state in ("Ready for Review", "Awaiting Confirmation", "Submitting", "Submitted", "Failed"):
            with st.container(border=True):
                st.markdown("## 📋 Application Review & Submission")
                st.write(f"**Status:** `{cur_app_state}` | **Application ID:** `{cur_app_id}`")

                for item in agent_state.get("review_summary", []):
                    tag = " (Protected)" if item.get("sensitive") == "true" else ""
                    st.write(f"- **{item['label']}{tag}:** `{item['value']}`")

                editable = [f["field_key"] for f in schema if f.get("input_type") != "file"]
                if editable and cur_app_state != "Submitted":
                    ec1, ec2 = st.columns([2, 1])
                    edit_choice = ec1.selectbox("Edit Information", options=editable)
                    if ec2.button("Edit Field", use_container_width=True):
                        r = requests.post(
                            f"{BACKEND_URL}/agent/edit",
                            json={"session_id": st.session_state.session_id, "field_key": edit_choice},
                            timeout=15,
                        )
                        if r.status_code == 200:
                            _apply_agent_response(r.json(), sites)
                            st.rerun()
                        else:
                            st.error(r.json().get("detail", f"Backend returned status {r.status_code}."))

                verbal_ok = bool(agent_state.get("user_verbal_confirmed", False))
                verbal_icon = "✅" if verbal_ok else "⏳"
                verbal_txt = "Received" if verbal_ok else 'Say or type "Yes, submit" first'
                st.write(f"{verbal_icon} **Verbal Confirmation:** {verbal_txt}")

                if cur_app_state == "Submitted":
                    st.success(f"✅ Submitted! Reference Number: `{agent_state.get('reference_number')}` (Simulated Demo Portal)")
                else:
                    if cur_app_state == "Failed" and agent_state.get("error_info"):
                        st.error(f"Submission failed: {agent_state['error_info']}")

                    if st.button("Confirm and Submit", type="primary", use_container_width=True, disabled=st.session_state.is_submitting):
                        if not verbal_ok:
                            st.warning("Please provide verbal/text confirmation first (say or type 'Yes, submit').")
                        else:
                            st.session_state.is_submitting = True
                            with st.spinner("Submitting application..."):
                                r = requests.post(
                                    f"{BACKEND_URL}/agent/submit",
                                    json={"session_id": st.session_state.session_id, "physical_confirm": True},
                                    timeout=20,
                                )
                            st.session_state.is_submitting = False
                            if r.status_code == 200:
                                _apply_agent_response(r.json(), sites)
                                st.rerun()
                            else:
                                st.error(r.json().get("detail", f"Backend returned status {r.status_code}."))

    # RIGHT PANEL
    with right_col:
        with st.container(border=True):
            st.markdown(f'<div class="vox-section-title">💬 {lang_cfg["transcript_heading"]}</div>', unsafe_allow_html=True)
            st.session_state.live_captions = st.toggle(
                "Show live captions",
                value=st.session_state.live_captions,
            )
            st.markdown(f"**{lang_cfg['heard_label']}**")
            if st.session_state.live_captions and st.session_state.transcript:
                st.markdown(
                    f'<div class="vox-chat-bubble user">{html.escape(st.session_state.transcript)}</div>',
                    unsafe_allow_html=True,
                )
            elif st.session_state.live_captions:
                st.caption("Your recognized speech will appear here.")

            st.markdown(f"**{lang_cfg['reply_label']}**")
            if st.session_state.reply_text:
                st.markdown(
                    f'<div class="vox-chat-bubble">{html.escape(st.session_state.reply_text)}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Your assistant's response will appear here.")
            if st.session_state.reply_source:
                st.caption(f"Response source: {st.session_state.reply_source}")

            if st.session_state.audio_bytes:
                st.caption("Assistant voice response")
                st.audio(st.session_state.audio_bytes, format="audio/mp3", autoplay=True)

        with st.container(border=True):
            st.markdown(f'<div class="vox-section-title">💡 {lang_cfg["hints_heading"]}</div>', unsafe_allow_html=True)
            suggestions = [
                "Apply for an old-age pension",
                "How do I report a broken streetlight?",
                "Change my answer",
                "Yes, submit",
            ]
            for suggestion in suggestions:
                st.markdown(
                    f'<div class="vox-chat-bubble">{html.escape(suggestion)}</div>',
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
