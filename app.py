import asyncio
import base64
import hashlib
import io
import json
import os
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

from assistant import (
    SENSITIVE_WHY_EXPLANATIONS,
    answer_user_question,
    detect_control_command,
    detect_correction_intent,
    detect_service_from_text,
    extract_non_sensitive_entities,
    is_question_or_info_request,
    mask_sensitive_value,
    redact_sensitive_from_text,
    validate_sensitive_value,
)

SITES_PATH = Path(__file__).with_name("sites.json")
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MAX_AUDIO_BYTES = 10 * 1024 * 1024

APP_STATES = (
    "Started",
    "Collecting Information",
    "Awaiting User Input",
    "Ready for Review",
    "Awaiting Confirmation",
    "Submitting",
    "Submitted",
    "Failed",
)

LANGUAGES: dict[str, dict[str, Any]] = {
    "English": {
        "code": "en",
        "edge_voice": "en-IN-NeerjaNeural",
        "gtts_lang": "en",
        "portals_heading": "Connected Portals",
        "language_label": "Choose Language",
        "yellow_box_title": "Live Agentic Browser View (Yellow Box)",
        "yellow_box_empty": "Start by speaking or typing which service you need (e.g. Old Age Pension or Civic Grievance). VoxSeva will dynamically inspect the portal form and guide you step-by-step.",
        "mic_label": "Push-to-Talk (Speak in English / हिन्दी / বাংলা)",
        "chat_label": "Type your message (or switch seamlessly from voice)",
        "chat_placeholder": "e.g. I want to apply for an old-age pension",
        "send_btn": "Send",
        "reset_btn": "New Application",
        "transcript_heading": "Live Captions & Assistant",
        "heard_label": "Live Captions (You)",
        "reply_label": "VoxSeva Assistant",
        "hints_heading": "Try Saying",
        "key_notice": "GEMINI_API_KEY is not set — Level 1 (Local KB) and Level 2 (Website Retrieval) remain active.",
        "stt_unavailable": "Voice STT is unavailable or offline — text input is active.",
    },
    "हिन्दी": {
        "code": "hi",
        "edge_voice": "hi-IN-SwaraNeural",
        "gtts_lang": "hi",
        "portals_heading": "जुड़े हुए पोर्टल",
        "language_label": "भाषा चुनें",
        "yellow_box_title": "लाइव एजेंटिक ब्राउज़र दृश्य (येलो बॉक्स)",
        "yellow_box_empty": "बोलकर या लिखकर बताएं कि आपको कौन सी सेवा चाहिए। VoxSeva पोर्टल का फ़ॉर्म स्वतः जांचेगा और एक-एक प्रश्न पूछेगा।",
        "mic_label": "पुश-टू-टॉक (हिन्दी / বাংলা / English में बोलें)",
        "chat_label": "अपना संदेश लिखें",
        "chat_placeholder": "जैसे: मुझे वृद्धावस्था पेंशन के लिए आवेदन करना है",
        "send_btn": "भेजें",
        "reset_btn": "नया आवेदन",
        "transcript_heading": "लाइव कैप्शन और सहायक",
        "heard_label": "लाइव कैप्शन (आप)",
        "reply_label": "VoxSeva सहायक",
        "hints_heading": "उदाहरण",
        "key_notice": "GEMINI_API_KEY सेट नहीं है — लोकल नॉलेज बेस और वेबसाइट जानकारी सक्रिय है।",
        "stt_unavailable": "वॉइस STT उपलब्ध नहीं है — टेक्स्ट इनपुट सक्रिय है।",
    },
    "বাংলা": {
        "code": "bn",
        "edge_voice": "bn-IN-TanishaaNeural",
        "gtts_lang": "bn",
        "portals_heading": "সংযুক্ত পোর্টালসমূহ",
        "language_label": "ভাষা নির্বাচন করুন",
        "yellow_box_title": "লাইভ এজেন্টিক ব্রাউজার ভিউ (ইয়েলো বক্স)",
        "yellow_box_empty": "আপনার কোন পরিষেবা প্রয়োজন তা বলুন বা লিখুন। VoxSeva পোর্টালের ফর্মটি স্বয়ংক্রিয়ভাবে পরীক্ষা করে ধাপে ধাপে সাহায্য করবে।",
        "mic_label": "পুশ-টু-টক (বাংলা / हिन्दी / English-এ বলুন)",
        "chat_label": "আপনার বার্তা লিখুন",
        "chat_placeholder": "যেমন: আমি বার্ধক্য ভাতার জন্য আবেদন করতে চাই",
        "send_btn": "পাঠান",
        "reset_btn": "নতুন আবেদন",
        "transcript_heading": "লাইভ ক্যাপশন ও সহকারী",
        "heard_label": "লাইভ ক্যাপশন (আপনি)",
        "reply_label": "VoxSeva সহকারী",
        "hints_heading": "উদাহরণ",
        "key_notice": "GEMINI_API_KEY সেট করা নেই — লোকাল নলেজ বেস এবং ওয়েবসাইট তথ্য সক্রিয় আছে।",
        "stt_unavailable": "ভয়েস STT উপলব্ধ নয় — টেক্সট ইনপুট সক্রিয় আছে।",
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


def check_backend_health() -> bool:
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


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
    """In-memory speech-to-text without saving audio files to disk."""
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return None, "Audio clip exceeds 10 MB limit"
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        locale_map = {"en": "en-IN", "hi": "hi-IN", "bn": "bn-IN"}
        text = str(recognizer.recognize_google(audio_data, language=locale_map.get(lang_cfg["code"], "en-IN"))).strip()
        return (text if text else None), None
    except Exception as exc:
        return None, str(exc)


def synthesize_tts(text: str, lang_cfg: dict[str, Any], slow: bool = False) -> bytes | None:
    """Synthesize spoken response; supports slow mode and silent offline fallback."""
    clean = redact_sensitive_from_text(text).strip()
    if not clean:
        return None

    async def _edge_tts() -> bytes:
        import edge_tts

        rate = "-22%" if slow else "+0%"
        communicate = edge_tts.Communicate(clean, lang_cfg["edge_voice"], rate=rate)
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


def _new_app_session() -> dict[str, Any]:
    return {
        "application_id": f"APP-{uuid.uuid4().hex[:6].upper()}",
        "selected_service": None,
        "state": "Started",
        "collected_data": {},
        "sensitive_data": {},
        "detected_schema": [],
        "field_mapping": {},
        "current_question_field": None,
        "question_history": [],
        "user_verbal_confirmed": False,
        "submission_status": "Not Started",
        "reference_number": None,
        "submission_error": None,
        "is_submitting": False,
        "document_consent": False,
        "security_blocked": False,
        "security_reason": None,
    }


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "language": "English",
        "app_session": _new_app_session(),
        "applications_history": [],
        "chat_history": [],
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
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _save_to_history(app_sess: dict[str, Any], sites: dict[str, Any]) -> None:
    if not app_sess.get("selected_service"):
        return
    service_name = sites.get(app_sess["selected_service"], {}).get("name", app_sess["selected_service"])
    record = {
        "application_id": app_sess["application_id"],
        "service": service_name,
        "state": app_sess["state"],
        "reference_number": app_sess.get("reference_number") or "—",
    }
    history: list[dict[str, Any]] = st.session_state.applications_history
    for idx, item in enumerate(history):
        if item["application_id"] == record["application_id"]:
            history[idx] = record
            return
    history.insert(0, record)


def _get_missing_fields(app_sess: dict[str, Any]) -> list[dict[str, Any]]:
    schema = app_sess.get("detected_schema", [])
    collected = app_sess.get("collected_data", {})
    sensitive = app_sess.get("sensitive_data", {})
    missing: list[dict[str, Any]] = []
    for f in schema:
        fk = f["field_key"]
        if f.get("input_type") == "file":
            continue
        has_val = bool(sensitive.get(fk)) if f.get("sensitive") else bool(collected.get(fk))
        if f.get("required") and not has_val:
            missing.append(f)
    # If portal had no HTML `required` attributes, still collect core non-file fields
    if not missing and schema:
        for f in schema:
            fk = f["field_key"]
            if f.get("input_type") == "file":
                continue
            has_val = bool(sensitive.get(fk)) if f.get("sensitive") else bool(collected.get(fk))
            if not has_val:
                missing.append(f)
                break
    return missing


def _inspect_selected_portal(target_site: str) -> dict[str, Any]:
    try:
        resp = requests.post(f"{BACKEND_URL}/inspect", json={"target_site": target_site}, timeout=20)
        return resp.json()
    except Exception as exc:
        return {"status": "error", "error": str(exc), "fields": []}


def _fill_portal_fields(app_sess: dict[str, Any]) -> dict[str, Any]:
    target_site = app_sess["selected_service"]
    actions: list[dict[str, Any]] = []
    for f in app_sess.get("detected_schema", []):
        fk = f["field_key"]
        val = app_sess["sensitive_data"].get(fk) if f.get("sensitive") else app_sess["collected_data"].get(fk)
        if val:
            actions.append(
                {
                    "field_key": fk,
                    "selector": f.get("selector", ""),
                    "input_type": f.get("input_type", "text"),
                    "value": str(val),
                    "frame_index": int(f.get("frame_index", 0)),
                }
            )
    try:
        resp = requests.post(f"{BACKEND_URL}/fill", json={"target_site": target_site, "actions": actions}, timeout=25)
        return resp.json()
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def _ask_next_question(app_sess: dict[str, Any], ack_prefix: str = "") -> str:
    missing = _get_missing_fields(app_sess)
    if not missing:
        app_sess["current_question_field"] = None
        app_sess["state"] = "Ready for Review"
        fill_res = _fill_portal_fields(app_sess)
        if fill_res.get("latest_screenshot"):
            st.session_state.last_screenshot = fill_res["latest_screenshot"]
            st.session_state.used_fallback = bool(fill_res.get("used_fallback", False))
        msg = (
            f"{ack_prefix}All required information has been collected and filled into the form. "
            "Please review your details below. Say or type 'Yes, submit' and then click 'Confirm and Submit'."
        ).strip()
        return msg

    next_field = missing[0]
    fk = next_field["field_key"]
    if app_sess["current_question_field"] and app_sess["current_question_field"] != fk:
        app_sess["question_history"].append(app_sess["current_question_field"])
    app_sess["current_question_field"] = fk

    if next_field.get("sensitive"):
        app_sess["state"] = "Awaiting User Input"
        why = SENSITIVE_WHY_EXPLANATIONS.get(fk, f"Your {next_field['label']} is required by the portal.")
        return (
            f"{ack_prefix}{why} For your privacy, please enter your {next_field['label']} manually in the secure field below instead of speaking it."
        ).strip()

    app_sess["state"] = "Collecting Information"
    opts = next_field.get("options", [])
    opts_hint = f" (Options: {', '.join(opts[:5])})" if opts else ""
    return f"{ack_prefix}What is your {next_field['label']}{opts_hint}?".strip()


def _respond(text: str, lang_cfg: dict[str, Any], source: str = "") -> None:
    safe_reply = redact_sensitive_from_text(text)
    st.session_state.reply_text = safe_reply
    st.session_state.reply_source = source
    st.session_state.chat_history.append({"role": "assistant", "text": safe_reply})
    st.session_state.audio_bytes = synthesize_tts(safe_reply, lang_cfg, slow=st.session_state.speak_slowly)


def process_user_message(raw_text: str, sites: dict[str, Any], lang_cfg: dict[str, Any]) -> None:
    # Stop any ongoing speech output immediately when user speaks/types
    st.session_state.audio_bytes = None
    safe_user_text = redact_sensitive_from_text(raw_text.strip())
    st.session_state.transcript = safe_user_text
    st.session_state.chat_history.append({"role": "user", "text": safe_user_text})

    app_sess = st.session_state.app_session
    cmd = detect_control_command(raw_text)

    if cmd == "stop_speaking":
        st.session_state.reply_text = "Speech stopped. I am listening whenever you are ready."
        st.session_state.audio_bytes = None
        return

    if cmd == "repeat":
        last = st.session_state.reply_text or "There is nothing to repeat yet."
        _respond(last, lang_cfg)
        return

    if cmd == "speak_slowly":
        st.session_state.speak_slowly = True
        _respond("Okay, I will speak more slowly. " + (st.session_state.reply_text or ""), lang_cfg)
        return

    if cmd == "help":
        _respond(
            "You can name a service like Old Age Pension or Civic Grievance, answer one question at a time, "
            "ask questions about eligibility or documents, or say 'change my age' or 'go back' anytime.",
            lang_cfg,
        )
        return

    if cmd == "go_back":
        if app_sess["question_history"]:
            prev_field = app_sess["question_history"].pop()
            app_sess["current_question_field"] = prev_field
            app_sess["collected_data"].pop(prev_field, None)
            label = next(
                (f["label"] for f in app_sess["detected_schema"] if f["field_key"] == prev_field),
                prev_field.replace("_", " ").title(),
            )
            _respond(f"Going back. Please provide your {label}.", lang_cfg)
        else:
            _respond("We are at the beginning of the application. Which service would you like to apply for?", lang_cfg)
        _save_to_history(app_sess, sites)
        return

    if cmd == "confirm_submit":
        if app_sess["state"] in ("Ready for Review", "Awaiting Confirmation"):
            app_sess["user_verbal_confirmed"] = True
            app_sess["state"] = "Awaiting Confirmation"
            _respond(
                "Verbal confirmation received. Please click the 'Confirm and Submit' button below to complete your submission.",
                lang_cfg,
            )
        else:
            _respond("Please finish providing the required details before confirming submission.", lang_cfg)
        _save_to_history(app_sess, sites)
        return

    # Three-level informational Q&A fallback if user asks a question
    if is_question_or_info_request(raw_text):
        ans, src = answer_user_question(raw_text, app_sess.get("selected_service"), sites, st.session_state.chat_history)
        _respond(ans, lang_cfg, source=src)
        return

    # Prevent mutating an already-submitted application
    if app_sess["state"] == "Submitted":
        _respond(
            f"Your application {app_sess['application_id']} is already submitted (Ref: {app_sess.get('reference_number')}). "
            "Click 'New Application' to start another one.",
            lang_cfg,
        )
        return

    # Select and dynamically inspect portal if not selected yet
    if not app_sess["selected_service"]:
        detected_site = detect_service_from_text(raw_text, sites)
        if not detected_site:
            _respond(
                "Sure, I can help you. Please tell me which government service you need, such as Old Age Pension or Civic Grievance.",
                lang_cfg,
            )
            return

        inspect_res = _inspect_selected_portal(detected_site)
        if inspect_res.get("latest_screenshot"):
            st.session_state.last_screenshot = inspect_res["latest_screenshot"]
            st.session_state.used_fallback = bool(inspect_res.get("used_fallback", False))

        if inspect_res.get("security_blocked"):
            app_sess["selected_service"] = detected_site
            app_sess["security_blocked"] = True
            app_sess["security_reason"] = inspect_res.get("security_reason")
            _respond(inspect_res.get("security_reason", "Portal requires manual completion."), lang_cfg)
            _save_to_history(app_sess, sites)
            return

        if inspect_res.get("status") == "error" or not inspect_res.get("fields"):
            err_detail = inspect_res.get("error", "No form fields detected yet.")
            _respond(
                f"Could not inspect the portal right now ({err_detail}). Please wait for the backend to be Ready and try again.",
                lang_cfg,
            )
            return

        app_sess["selected_service"] = detected_site
        app_sess["state"] = "Collecting Information"

        fields = inspect_res.get("fields", [])
        app_sess["detected_schema"] = fields
        app_sess["field_mapping"] = {f["field_key"]: f["selector"] for f in fields}

        extracted = extract_non_sensitive_entities(raw_text, fields, None)
        app_sess["collected_data"].update(extracted)
        site_name = sites[detected_site].get("name", detected_site)
        next_q = _ask_next_question(app_sess, ack_prefix=f"I have opened {site_name} and inspected {len(fields)} fields. ")
        _respond(next_q, lang_cfg)
        _save_to_history(app_sess, sites)
        return

    # Handle natural corrections at any point
    is_corr, corr_field = detect_correction_intent(raw_text, app_sess["detected_schema"])
    if is_corr:
        if corr_field:
            field_meta = next((f for f in app_sess["detected_schema"] if f["field_key"] == corr_field), None)
            if field_meta and field_meta.get("sensitive"):
                app_sess["sensitive_data"].pop(corr_field, None)
                app_sess["current_question_field"] = corr_field
                app_sess["state"] = "Awaiting User Input"
                _respond(
                    f"No problem. Please enter your updated {field_meta['label']} manually in the secure field below.",
                    lang_cfg,
                )
                _save_to_history(app_sess, sites)
                return

            updated = extract_non_sensitive_entities(raw_text, app_sess["detected_schema"], corr_field)
            if corr_field in updated:
                app_sess["collected_data"][corr_field] = updated[corr_field]
                if app_sess["state"] in ("Ready for Review", "Awaiting Confirmation"):
                    _fill_portal_fields(app_sess)
                next_q = _ask_next_question(
                    app_sess,
                    ack_prefix=f"No problem. I have updated your {corr_field.replace('_', ' ')} to {updated[corr_field]}. ",
                )
                _respond(next_q, lang_cfg)
                _save_to_history(app_sess, sites)
                return

            app_sess["current_question_field"] = corr_field
            _respond(f"Sure, what should I update your {corr_field.replace('_', ' ')} to?", lang_cfg)
            return

        _respond("Sure, which detail would you like to change (for example, age, address, or phone number)?", lang_cfg)
        return

    # Normal conversational continuation: extract non-sensitive entities & ask next missing field
    extracted = extract_non_sensitive_entities(
        raw_text,
        app_sess["detected_schema"],
        app_sess.get("current_question_field"),
    )
    ack = ""
    if extracted:
        app_sess["collected_data"].update(extracted)
        ack = "Thank you. "
        # Live-fill newly collected fields into Playwright
        fill_res = _fill_portal_fields(app_sess)
        if fill_res.get("latest_screenshot"):
            st.session_state.last_screenshot = fill_res["latest_screenshot"]
            st.session_state.used_fallback = bool(fill_res.get("used_fallback", False))

    next_q = _ask_next_question(app_sess, ack_prefix=ack)
    _respond(next_q, lang_cfg)
    _save_to_history(app_sess, sites)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #f8fafc; color: #0f172a; }
        .vox-topnav {
            background: linear-gradient(90deg, #0b5ed7 0%, #1d4ed8 100%);
            color: #ffffff; padding: 14px 22px; border-radius: 12px; margin-bottom: 16px;
            display: flex; justify-content: space-between; align-items: center;
        }
        .vox-topnav h1 { margin: 0; font-size: 28px; font-weight: 800; color: #ffffff; }
        .vox-topnav p { margin: 2px 0 0 0; font-size: 14px; color: #dbeafe; }
        .vox-badge-ready { background: #16a34a; color: #fff; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 13px; }
        .vox-badge-starting { background: #d97706; color: #fff; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 13px; }
        .vox-green-panel { background-color: #e8f5e9; border: 2px solid #2e7d32; border-radius: 12px; padding: 14px; color: #1b5e20; }
        .vox-portal-card { background: #ffffff; border-left: 5px solid #2e7d32; border-radius: 8px; padding: 9px 11px; margin-bottom: 8px; font-size: 14px; color: #111827; }
        .vox-yellow-box { background-color: #fffde7; border: 3px solid #fbc02d; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
        .vox-transcript-box { background: #ffffff; border: 2px solid #2e7d32; border-radius: 8px; padding: 10px 12px; font-size: 15px; color: #0f172a; margin-bottom: 10px; }
        [data-testid="stAudioInput"] { border: 3px solid #7e22ce !important; border-radius: 12px !important; background-color: #f3e8ff !important; padding: 6px !important; }
        [data-testid="stAudioInput"] button { background-color: #7e22ce !important; color: #ffffff !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="VoxSeva - Agentic Voice Assistant", layout="wide")
    init_session_state()
    inject_custom_css()

    backend_ready = check_backend_health()
    sites = get_portals(backend_ready)
    app_sess = st.session_state.app_session
    lang_cfg = LANGUAGES[st.session_state.language]

    badge_html = (
        '<span class="vox-badge-ready">● Ready</span>'
        if backend_ready
        else '<span class="vox-badge-starting">● Backend starting...</span>'
    )
    st.markdown(
        f"""
        <div class="vox-topnav">
          <div>
            <h1>VoxSeva</h1>
            <p>Continuous Multilingual Voice-First Agentic Assistant | Session: {app_sess['application_id']} | State: <strong>{app_sess['state']}</strong></p>
          </div>
          <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not GEMINI_API_KEY:
        st.info(f"ℹ️ {lang_cfg['key_notice']}")

    left_col, center_col, right_col = st.columns([1.0, 1.8, 1.2], gap="medium")

    # LEFT PANEL: Language, Portals, Progress & Applications Dashboard
    with left_col:
        st.markdown('<div class="vox-green-panel">', unsafe_allow_html=True)
        selected_lang = st.selectbox(
            lang_cfg["language_label"],
            options=list(LANGUAGES.keys()),
            index=list(LANGUAGES.keys()).index(st.session_state.language),
        )
        if selected_lang != st.session_state.language:
            st.session_state.language = selected_lang
            st.rerun()

        st.markdown(f"### {lang_cfg['portals_heading']}")
        for key, info in sites.items():
            st.markdown(
                f"""<div class="vox-portal-card"><strong>{info.get('name', key)}</strong><br/><small>{info.get('description', '')}</small></div>""",
                unsafe_allow_html=True,
            )

        if app_sess.get("detected_schema"):
            total = len([f for f in app_sess["detected_schema"] if f.get("input_type") != "file"])
            missing = len(_get_missing_fields(app_sess))
            done = max(0, total - missing)
            st.markdown("**Application Progress**")
            st.progress(done / total if total else 0.0, text=f"{done}/{total} fields collected")

        if st.session_state.applications_history:
            st.markdown("**Applications Dashboard**")
            for rec in st.session_state.applications_history[:5]:
                st.caption(f"• `{rec['application_id']}` — {rec['service']} (**{rec['state']}**) | Ref: `{rec['reference_number']}`")
        st.markdown("</div>", unsafe_allow_html=True)

    # CENTER PANEL: Yellow Box, Voice Controls, Secure Sensitive Input, Review & Submit
    with center_col:
        st.markdown(f'<div class="vox-yellow-box"><h3>{lang_cfg["yellow_box_title"]}</h3>', unsafe_allow_html=True)
        if st.session_state.last_screenshot:
            st.image(base64.b64decode(st.session_state.last_screenshot), use_container_width=True)
            if st.session_state.used_fallback:
                st.caption("⚠️ External portal unreachable — using local simulated portal.")
        else:
            st.info(lang_cfg["yellow_box_empty"])
        st.markdown("</div>", unsafe_allow_html=True)

        # Voice Controls Bar
        vc1, vc2, vc3, vc4, vc5 = st.columns(5)
        if vc1.button("⏹ Stop Speaking", use_container_width=True):
            st.session_state.audio_bytes = None
            st.rerun()
        if vc2.button("🔁 Repeat", use_container_width=True):
            process_user_message("repeat", sites, lang_cfg)
            st.rerun()
        if vc3.button("🐢 Slow", use_container_width=True):
            st.session_state.speak_slowly = not st.session_state.speak_slowly
            st.rerun()
        if vc4.button("⬅ Go Back", use_container_width=True):
            process_user_message("go back", sites, lang_cfg)
            st.rerun()
        if vc5.button("❓ Help", use_container_width=True):
            process_user_message("help", sites, lang_cfg)
            st.rerun()

        st.session_state.live_captions = st.toggle("Live Captions", value=st.session_state.live_captions)

        # Purple Mic (Push-to-Talk)
        audio_val = st.audio_input(lang_cfg["mic_label"])
        if audio_val is not None:
            raw_audio = audio_val.getvalue()
            audio_hash = hashlib.sha256(raw_audio).hexdigest()
            if audio_hash != st.session_state.last_audio_hash:
                st.session_state.last_audio_hash = audio_hash
                st.session_state.audio_bytes = None  # Stop assistant speech on user voice
                with st.spinner("Transcribing..."):
                    transcript_text, err = transcribe_audio_bytes(raw_audio, lang_cfg)
                if transcript_text:
                    st.session_state.stt_error = None
                    process_user_message(transcript_text, sites, lang_cfg)
                    st.rerun()
                else:
                    st.session_state.stt_error = err or "Empty transcript"

        if st.session_state.stt_error:
            st.warning(f"{lang_cfg['stt_unavailable']} ({st.session_state.stt_error})")

        # Text Input Fallback / Seamless Switching
        with st.form("vox_chat_form", clear_on_submit=True):
            typed_text = st.text_input(lang_cfg["chat_label"], placeholder=lang_cfg["chat_placeholder"])
            c1, c2 = st.columns([3, 1])
            sent = c1.form_submit_button(lang_cfg["send_btn"], use_container_width=True)
            reset = c2.form_submit_button(lang_cfg["reset_btn"], use_container_width=True)

        if sent and typed_text.strip():
            process_user_message(typed_text.strip(), sites, lang_cfg)
            st.rerun()

        if reset:
            try:
                requests.post(f"{BACKEND_URL}/reset", timeout=3)
            except Exception:
                pass
            st.session_state.app_session = _new_app_session()
            st.session_state.last_screenshot = None
            st.session_state.transcript = ""
            st.session_state.reply_text = ""
            st.session_state.audio_bytes = None
            st.rerun()

        # Secure Manual Input for Sensitive Fields (NEVER spoken)
        cur_fk = app_sess.get("current_question_field")
        cur_meta = next((f for f in app_sess.get("detected_schema", []) if f["field_key"] == cur_fk), None)
        if cur_meta and cur_meta.get("sensitive"):
            with st.container(border=True):
                st.markdown(f"### 🔒 Secure Manual Entry: {cur_meta['label']}")
                st.caption("For your privacy, sensitive fields are entered manually and masked from logs, transcripts, and AI prompts.")
                with st.form("secure_sensitive_form"):
                    sens_val = st.text_input(
                        f"Enter {cur_meta['label']}",
                        type="password" if cur_fk in ("aadhaar", "pan", "bank_account", "password", "otp") else "default",
                        key=f"sens_input_{cur_fk}",
                    )
                    save_sens = st.form_submit_button("Save Securely", type="primary")
                if save_sens:
                    ok, err_msg = validate_sensitive_value(cur_fk, sens_val)
                    if not ok:
                        st.error(err_msg)
                    else:
                        app_sess["sensitive_data"][cur_fk] = sens_val.strip()
                        fill_res = _fill_portal_fields(app_sess)
                        if fill_res.get("latest_screenshot"):
                            st.session_state.last_screenshot = fill_res["latest_screenshot"]
                        next_q = _ask_next_question(app_sess, ack_prefix="Thank you. I have received the information securely. ")
                        _respond(next_q, lang_cfg)
                        _save_to_history(app_sess, sites)
                        st.rerun()

        # Explicit Document Access Consent (if portal has file upload)
        if any(f.get("input_type") == "file" for f in app_sess.get("detected_schema", [])):
            app_sess["document_consent"] = st.checkbox(
                "I explicitly consent to reviewing and attaching supporting documents manually (never sent to external AI).",
                value=app_sess.get("document_consent", False),
            )

        # Review & Functional Submission Screen
        if app_sess["state"] in ("Ready for Review", "Awaiting Confirmation", "Submitting", "Submitted", "Failed"):
            with st.container(border=True):
                st.markdown("## 📋 Application Review & Submission")
                st.write(f"**Status:** `{app_sess['state']}` | **Application ID:** `{app_sess['application_id']}`")

                for f in app_sess.get("detected_schema", []):
                    fk = f["field_key"]
                    if f.get("sensitive"):
                        val = mask_sensitive_value(fk, app_sess["sensitive_data"].get(fk, ""))
                        st.write(f"- **{f['label']} (Protected):** `{val}`")
                    elif f.get("input_type") != "file":
                        val = app_sess["collected_data"].get(fk, "—")
                        st.write(f"- **{f['label']}:** {val}")

                # Edit Information option
                editable = [f["field_key"] for f in app_sess.get("detected_schema", []) if f.get("input_type") != "file"]
                if editable and app_sess["state"] != "Submitted":
                    ec1, ec2 = st.columns([2, 1])
                    edit_choice = ec1.selectbox("Edit Information (select a field to correct)", options=editable)
                    if ec2.button("Edit Selected Field", use_container_width=True):
                        app_sess["current_question_field"] = edit_choice
                        app_sess["user_verbal_confirmed"] = False
                        edit_meta = next((f for f in app_sess["detected_schema"] if f["field_key"] == edit_choice), None)
                        if edit_meta and edit_meta.get("sensitive"):
                            app_sess["sensitive_data"].pop(edit_choice, None)
                            app_sess["state"] = "Awaiting User Input"
                            _respond(
                                f"Sure, please enter your updated {edit_meta['label']} manually in the secure field below.",
                                lang_cfg,
                            )
                        else:
                            app_sess["state"] = "Collecting Information"
                            _respond(f"Sure, let's update {edit_choice.replace('_', ' ')}. Please provide the new value.", lang_cfg)
                        st.rerun()

                # Dual-Confirmation Gate: Verbal confirmation + Physical Confirm and Submit button
                verbal_icon = "✅" if app_sess["user_verbal_confirmed"] else "⏳"
                verbal_status = "Received" if app_sess["user_verbal_confirmed"] else 'Say or type "Yes, submit" first'
                st.write(f"{verbal_icon} **Verbal Confirmation:** {verbal_status}")

                if app_sess["state"] == "Submitted":
                    st.success(f"✅ Submitted! Reference Number: `{app_sess['reference_number']}` (Simulated Demo Portal)")
                else:
                    if app_sess["state"] == "Failed" and app_sess.get("submission_error"):
                        st.error(f"Submission failed: {app_sess['submission_error']} — Your entered details are preserved; you can retry.")

                    submit_disabled = bool(app_sess["is_submitting"])
                    if st.button("Confirm and Submit", type="primary", use_container_width=True, disabled=submit_disabled):
                        if not app_sess["user_verbal_confirmed"]:
                            st.warning("Please provide verbal/text confirmation first (say or type 'Yes, submit').")
                        else:
                            app_sess["is_submitting"] = True
                            app_sess["state"] = "Submitting"
                            with st.spinner("Submitting application..."):
                                try:
                                    sub_resp = requests.post(
                                        f"{BACKEND_URL}/submit",
                                        json={
                                            "target_site": app_sess["selected_service"],
                                            "confirm": True,
                                            "used_fallback": st.session_state.used_fallback,
                                        },
                                        timeout=15,
                                    ).json()
                                except Exception as exc:
                                    sub_resp = {"status": "failed", "error": str(exc)}
                            app_sess["is_submitting"] = False
                            if sub_resp.get("status") == "submitted":
                                app_sess["state"] = "Submitted"
                                app_sess["reference_number"] = sub_resp.get("reference_number")
                                app_sess["submission_error"] = None
                                if sub_resp.get("latest_screenshot"):
                                    st.session_state.last_screenshot = sub_resp["latest_screenshot"]
                                _respond(sub_resp.get("message", "Application submitted."), lang_cfg)
                            else:
                                app_sess["state"] = "Failed"
                                app_sess["submission_error"] = sub_resp.get("error", "Unknown error")
                                _respond(f"Submission failed: {app_sess['submission_error']}. You can retry safely.", lang_cfg)
                            _save_to_history(app_sess, sites)
                            st.rerun()

    # RIGHT PANEL: Live Captions, Assistant Reply, TTS Audio, Hints
    with right_col:
        st.markdown('<div class="vox-green-panel">', unsafe_allow_html=True)
        st.markdown(f"<h3>{lang_cfg['transcript_heading']}</h3>", unsafe_allow_html=True)

        if st.session_state.live_captions:
            st.markdown(f"**{lang_cfg['heard_label']}:**")
            st.markdown(f'<div class="vox-transcript-box">{st.session_state.transcript or "—"}</div>', unsafe_allow_html=True)

        st.markdown(f"**{lang_cfg['reply_label']}:**")
        st.markdown(f'<div class="vox-transcript-box">{st.session_state.reply_text or "—"}</div>', unsafe_allow_html=True)
        if st.session_state.reply_source:
            st.caption(f"Source: {st.session_state.reply_source}")

        if st.session_state.audio_bytes:
            st.audio(st.session_state.audio_bytes, format="audio/mp3", autoplay=True)

        st.markdown(f"### {lang_cfg['hints_heading']}")
        st.markdown(
            """
            - **Start:** `I want to apply for an old-age pension`
            - **Question (KB / Web / Gemini):** `Who is eligible for old age pension?`
            - **Correction:** `Wait, I want to correct my age. It is 65.`
            - **Confirm:** `Yes, submit`
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
