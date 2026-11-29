import asyncio
import base64
import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import requests
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

SITES_PATH = Path(__file__).with_name("sites.json")
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB cap to prevent memory/disk bloat

CRITICAL_FIELDS = {"first_name", "last_name", "full_name", "mobile", "email"}

LANGUAGES: dict[str, dict[str, Any]] = {
    "English": {
        "code": "en",
        "edge_voice": "en-IN-NeerjaNeural",
        "gtts_lang": "en",
        "whisper_lang": "en",
        "portals_heading": "Connected Portals",
        "language_label": "Choose Language",
        "yellow_box_title": "Live Agentic Browser View (Yellow Box)",
        "yellow_box_empty": "Speak or type a request below. VoxSeva will open the portal, fill the form fields, and show the live browser screenshot here.",
        "mic_label": "Speak your request (Hindi / Bengali / English)",
        "demo_mode_label": "Demo Mode (Type your request if mic/STT is unavailable)",
        "demo_placeholder": "e.g. Mujhe pension chahiye, mera naam Rahul Sharma hai, mobile 9876543210",
        "send_btn": "Process Request",
        "reset_btn": "Reset Browser",
        "transcript_heading": "Live Transcript & Agent Reply",
        "heard_label": "What VoxSeva Heard",
        "reply_label": "Agent Reply",
        "confirm_question": "Is this correct? Please confirm before I fill the form:",
        "yes_btn": "Yes, Fill Form",
        "no_btn": "No, Cancel",
        "hints_heading": "Demo Hints",
        "clarify": "I could not tell which government service you need. Please mention 'pension' or 'grievance / streetlight / complaint'.",
        "cancelled": "Okay, I cancelled that action. Please speak or type your details again.",
        "filled_ok": "I have filled the {site_name} form with your details. Please review the screenshot before submitting.",
        "filled_err": "I tried to open {site_name}, but encountered an issue: {err}",
        "key_notice": "GEMINI_API_KEY is not set — running with built-in multilingual regex/keyword extractor.",
        "whisper_unavailable": "Voice STT is unavailable or offline — Demo Mode text input is active.",
    },
    "हिन्दी": {
        "code": "hi",
        "edge_voice": "hi-IN-SwaraNeural",
        "gtts_lang": "hi",
        "whisper_lang": "hi",
        "portals_heading": "जुड़े हुए पोर्टल",
        "language_label": "भाषा चुनें",
        "yellow_box_title": "लाइव एजेंटिक ब्राउज़र दृश्य (येलो बॉक्स)",
        "yellow_box_empty": "नीचे बोलें या टाइप करें। VoxSeva पोर्टल खोलेगा, फ़ॉर्म भरेगा और यहाँ स्क्रीनशॉट दिखाएगा।",
        "mic_label": "अपनी बात बोलें (हिन्दी / বাংলা / English)",
        "demo_mode_label": "डेमो मोड (माइक/Whisper उपलब्ध न हो तो यहाँ टाइप करें)",
        "demo_placeholder": "जैसे: Mujhe pension chahiye, mera naam Rahul Sharma hai, mobile 9876543210",
        "send_btn": "अनुरोध भेजें",
        "reset_btn": "ब्राउज़र रीसेट करें",
        "transcript_heading": "लाइव ट्रांसक्रिप्ट और एजेंट उत्तर",
        "heard_label": "जो सुना गया",
        "reply_label": "एजेंट का उत्तर",
        "confirm_question": "क्या यह जानकारी सही है? फ़ॉर्म भरने से पहले पुष्टि करें:",
        "yes_btn": "हाँ, फ़ॉर्म भरें",
        "no_btn": "नहीं, रद्द करें",
        "hints_heading": "डेमो उदाहरण",
        "clarify": "मैं समझ नहीं पाया कि आपको कौन सी सेवा चाहिए। कृपया 'पेंशन' या 'शिकायत / स्ट्रीटलाइट' बताएं।",
        "cancelled": "ठीक है, मैंने इसे रद्द कर दिया है। कृपया अपनी जानकारी दोबारा बोलें या लिखें।",
        "filled_ok": "मैंने {site_name} फ़ॉर्म भर दिया है। कृपया जमा करने से पहले स्क्रीनशॉट जांच लें।",
        "filled_err": "{site_name} खोलने में समस्या आई: {err}",
        "key_notice": "GEMINI_API_KEY सेट नहीं है — अंतर्निहित बहुभाषी कीवर्ड/रेजेक्स मोड सक्रिय है।",
        "whisper_unavailable": "Whisper STT उपलब्ध नहीं है — डेमो मोड टेक्स्ट इनपुट सक्रिय है।",
    },
    "বাংলা": {
        "code": "bn",
        "edge_voice": "bn-IN-TanishaaNeural",
        "gtts_lang": "bn",
        "whisper_lang": "bn",
        "portals_heading": "সংযুক্ত পোর্টালসমূহ",
        "language_label": "ভাষা নির্বাচন করুন",
        "yellow_box_title": "লাইভ এজেন্টিক ব্রাউজার ভিউ (ইয়েলো বক্স)",
        "yellow_box_empty": "নিচে বলুন বা টাইপ করুন। VoxSeva পোর্টাল খুলে ফর্ম পূরণ করবে এবং এখানে স্ক্রিনশট দেখাবে।",
        "mic_label": "আপনার অনুরোধ বলুন (বাংলা / हिन्दी / English)",
        "demo_mode_label": "ডেমো মোড (মাইক/Whisper না থাকলে এখানে টাইপ করুন)",
        "demo_placeholder": "যেমন: আমার বার্ধক্য ভাতা দরকার, নাম সুমন ঘোষ, মোবাইল 9830012345",
        "send_btn": "অনুরোধ পাঠান",
        "reset_btn": "ব্রাউজার রিসেট করুন",
        "transcript_heading": "লাইভ ট্রান্সক্রিপ্ট ও এজেন্টের উত্তর",
        "heard_label": "যা শোনা গেছে",
        "reply_label": "এজেন্টের উত্তর",
        "confirm_question": "এই তথ্যগুলো কি সঠিক? ফর্ম পূরণ করার আগে নিশ্চিত করুন:",
        "yes_btn": "হ্যাঁ, ফর্ম পূরণ করুন",
        "no_btn": "না, বাতিল করুন",
        "hints_heading": "ডেমো উদাহরণ",
        "clarify": "আপনি কোন সরকারি পরিষেবা চাইছেন তা বুঝতে পারিনি। অনুগ্রহ করে 'পেনশন / বার্ধক্য ভাতা' বা 'অভিযোগ / স্ট্রিটলাইট' উল্লেখ করুন।",
        "cancelled": "ঠিক আছে, আমি এটি বাতিল করেছি। অনুগ্রহ করে আবার বলুন বা টাইপ করুন।",
        "filled_ok": "আমি {site_name} ফর্মটি আপনার তথ্য দিয়ে পূরণ করেছি। জমা দেওয়ার আগে স্ক্রিনশটটি যাচাই করুন।",
        "filled_err": "{site_name} খুলতে সমস্যা হয়েছে: {err}",
        "key_notice": "GEMINI_API_KEY সেট করা নেই — বিল্ট-ইন বহুভাষিক কীওয়ার্ড/রেজেক্স এক্সট্র্যাক্টর চলছে।",
        "whisper_unavailable": "Whisper STT পাওয়া যায়নি — ডেমো মোড টেক্সট ইনপুট সক্রিয় আছে।",
    },
}


def load_sites_local() -> dict[str, Any]:
    """Load sites.json directly so the UI works even before backend is ready."""
    if not SITES_PATH.exists():
        return {}
    try:
        with SITES_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def check_backend_health() -> tuple[bool, dict[str, Any]]:
    """Check FastAPI backend health without raising."""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=1.5)
        if resp.status_code == 200:
            return True, resp.json()
    except Exception:
        pass
    return False, {}


def get_portals(backend_ready: bool) -> dict[str, Any]:
    """Prefer live /sites from backend, falling back to local sites.json."""
    if backend_ready:
        try:
            resp = requests.get(f"{BACKEND_URL}/sites", timeout=1.5)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return load_sites_local()


def transcribe_audio_bytes(audio_bytes: bytes, lang_cfg: dict[str, Any]) -> tuple[str | None, str | None]:
    """Transcribe WAV bytes in-memory using lightweight SpeechRecognition (no local ML models)."""
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return None, "Audio clip exceeds 10 MB limit"
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        locale_map = {"en": "en-IN", "hi": "hi-IN", "bn": "bn-IN"}
        locale = locale_map.get(lang_cfg.get("code", "en"), "en-IN")
        text = str(recognizer.recognize_google(audio_data, language=locale)).strip()
        return (text if text else None), None
    except Exception as exc:
        return None, str(exc)


def synthesize_tts(text: str, lang_cfg: dict[str, Any]) -> bytes | None:
    """Generate MP3 bytes via edge-tts, falling back to gTTS, or None silently."""
    if not text.strip():
        return None

    async def _edge_tts_bytes() -> bytes:
        import edge_tts

        communicate = edge_tts.Communicate(text, lang_cfg["edge_voice"])
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    try:
        audio = asyncio.run(_edge_tts_bytes())
        if audio:
            return audio
    except Exception:
        pass

    try:
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text=text, lang=lang_cfg["gtts_lang"]).write_to_fp(buf)
        data = buf.getvalue()
        return data if data else None
    except Exception:
        return None


def _extract_with_gemini(user_text: str, sites: dict[str, Any]) -> dict[str, Any] | None:
    """Use Gemini REST API (via requests, no heavy SDK) to classify target_site and extract fields."""
    if not GEMINI_API_KEY:
        return None
    try:
        schema_summary = {
            k: {
                "name": v.get("name"),
                "keywords": v.get("keywords", []),
                "fields": list(v.get("field_map", {}).keys()),
            }
            for k, v in sites.items()
        }
        prompt = (
            "You are VoxSeva's intent & entity extractor for English, Hindi (Devanagari/Hinglish), and Bengali.\n"
            f"Available portals (JSON): {json.dumps(schema_summary, ensure_ascii=False)}\n"
            f"User request: {json.dumps(user_text, ensure_ascii=False)}\n\n"
            "Return ONLY valid JSON with keys:\n"
            '  "target_site": string key from available portals or null if unclear,\n'
            '  "actions": list of {"field": string_from_portal_fields, "value": string}\n'
            "Rules:\n"
            "- Only use field names listed in the chosen portal's fields.\n"
            "- If the portal expects first_name and last_name and the user gives a full name, split it.\n"
            "- If the portal expects full_name, keep the full name together.\n"
            "- Do not invent values not present in the user request.\n"
        )
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
        resp = requests.post(
            endpoint,
            params={"key": GEMINI_API_KEY},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=12,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        raw = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "target_site" in parsed and isinstance(parsed.get("actions"), list):
            return parsed
    except Exception:
        return None
    return None


def _normalize_digits(text: str) -> str:
    """Convert Devanagari and Bengali numerals to ASCII digits for mobile/address parsing."""
    trans_table = str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯", "01234567890123456789")
    return text.translate(trans_table)


def _extract_with_regex(user_text: str, sites: dict[str, Any]) -> dict[str, Any]:
    """Multilingual regex/keyword fallback for English, Hindi/Hinglish, and Bengali."""
    normalized = _normalize_digits(user_text)
    lower_text = normalized.lower()

    extra_keywords: dict[str, list[str]] = {
        "pension_portal": [
            "pension",
            "old age",
            "वृद्धावस्था",
            "पेंशन",
            "বার্ধক্য",
            "ভাতা",
            "পেনশন",
            "bhata",
        ],
        "grievance_portal": [
            "complaint",
            "grievance",
            "streetlight",
            "street light",
            "garbage",
            "water",
            "road",
            "शिकायत",
            "स्ट्रीटलाइट",
            "कचरा",
            "অভিযোগ",
            "রাস্তার আলো",
            "আবর্জনা",
            "obhijog",
            "shikayat",
        ],
    }

    target_site: str | None = None
    best_score = 0
    for site_key, site_cfg in sites.items():
        kws = list(site_cfg.get("keywords", [])) + extra_keywords.get(site_key, [])
        score = sum(1 for kw in kws if kw.lower() in lower_text)
        if score > best_score:
            best_score = score
            target_site = site_key

    if not target_site or target_site not in sites:
        return {"target_site": None, "actions": []}

    allowed_fields = set(sites[target_site].get("field_map", {}).keys())

    # Extract email
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", normalized)
    email_val = email_match.group(0) if email_match else None

    # Extract 10-digit mobile number
    mobile_match = re.search(r"(?:\+91[\s-]?)?([6-9]\d{9}|\d{10})\b", normalized)
    mobile_val = mobile_match.group(1) if mobile_match else None

    # Extract name across English, Hindi/Hinglish, and Bengali
    name_patterns = [
        r"(?:my name is|name is|i am|name\s*:)\s*([^\n,.;।]+?)(?=\s+(?:hai|and|aur|mobile|phone|email|address|at|pata|पता|ঠিকানা)\b|[,.;।]|$)",
        r"(?:mera naam|मेरा नाम|naam|नाम)\s*[:\-]?\s*([^\n,.;।]+?)(?=\s+(?:hai|हूँ|है|mobile|मोबाइल|phone|email|address|पता)\b|[,.;।]|$)",
        r"(?:আমার নাম|নাম)\s*[:\-]?\s*([^\n,.;।]+?)(?=\s+(?:মোবাইল|ফোন|ইমেইল|ঠিকানা|mobile|address|email)\b|[,.;।]|$)",
    ]
    full_name: str | None = None
    for pat in name_patterns:
        m = re.search(pat, normalized, flags=re.IGNORECASE | re.UNICODE)
        if m:
            candidate = m.group(1).strip(" :-,.")
            if candidate:
                full_name = candidate
                break

    # Extract address across English, Hindi, and Bengali
    addr_patterns = [
        r"(?:current address|address|pata|पता|ঠিকানা)\s*(?:is|hai|হল|:)?\s*([^\n.;।]+)",
    ]
    address_val: str | None = None
    for pat in addr_patterns:
        m = re.search(pat, normalized, flags=re.IGNORECASE | re.UNICODE)
        if m:
            candidate = m.group(1).strip(" :-,.")
            # Trim trailing mobile/email if captured
            candidate = re.split(r"\b(?:mobile|phone|email|মোবাইল|ईमेल)\b", candidate, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.")
            if candidate:
                address_val = candidate
                break

    actions: list[dict[str, str]] = []
    if full_name:
        if "full_name" in allowed_fields:
            actions.append({"field": "full_name", "value": full_name})
        else:
            parts = full_name.split()
            if "first_name" in allowed_fields and parts:
                actions.append({"field": "first_name", "value": parts[0]})
            if "last_name" in allowed_fields and len(parts) > 1:
                actions.append({"field": "last_name", "value": " ".join(parts[1:])})

    if email_val and "email" in allowed_fields:
        actions.append({"field": "email", "value": email_val})

    if mobile_val and "mobile" in allowed_fields:
        actions.append({"field": "mobile", "value": mobile_val})

    if address_val and "current_address" in allowed_fields:
        actions.append({"field": "current_address", "value": address_val})

    return {"target_site": target_site, "actions": actions}


def extract_intent_and_entities(user_text: str, sites: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Run Gemini first when configured, otherwise fall back to regex/keyword extractor."""
    gemini_res = _extract_with_gemini(user_text, sites)
    if gemini_res is not None:
        return gemini_res, "gemini"
    return _extract_with_regex(user_text, sites), "regex"


def format_readback(site_name: str, actions: list[dict[str, str]], lang_cfg: dict[str, Any]) -> str:
    """Format a human-friendly read-back summary for critical field confirmation."""
    details = ", ".join(f"{a['field'].replace('_', ' ')}: {a['value']}" for a in actions) if actions else "no fields"
    return f"{lang_cfg['confirm_question']} {site_name} -> {details}"


def execute_fill_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Send POST /fill to the FastAPI Playwright backend."""
    try:
        resp = requests.post(f"{BACKEND_URL}/fill", json=payload, timeout=30)
        return resp.json()
    except Exception as exc:
        return {"status": "error", "error": str(exc), "results": [], "latest_screenshot": None}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        .vox-topnav {
            background: linear-gradient(90deg, #0b5ed7 0%, #1d4ed8 100%);
            color: #ffffff;
            padding: 16px 24px;
            border-radius: 12px;
            margin-bottom: 18px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 4px 12px rgba(29, 78, 216, 0.2);
        }
        .vox-topnav h1 {
            margin: 0;
            font-size: 30px;
            font-weight: 800;
            letter-spacing: 0.4px;
            color: #ffffff;
        }
        .vox-topnav p {
            margin: 2px 0 0 0;
            font-size: 14px;
            color: #dbeafe;
        }
        .vox-badge-ready {
            background: #16a34a;
            color: #ffffff;
            padding: 6px 14px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 14px;
            border: 2px solid #bbf7d0;
        }
        .vox-badge-starting {
            background: #d97706;
            color: #ffffff;
            padding: 6px 14px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 14px;
            border: 2px solid #fde68a;
        }
        .vox-green-panel {
            background-color: #e8f5e9;
            border: 2px solid #2e7d32;
            border-radius: 12px;
            padding: 16px;
            color: #1b5e20;
        }
        .vox-green-panel h3 {
            margin-top: 0;
            color: #1b5e20;
            font-size: 20px;
        }
        .vox-portal-card {
            background: #ffffff;
            border-left: 5px solid #2e7d32;
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 10px;
            font-size: 15px;
            color: #111827;
        }
        .vox-yellow-box {
            background-color: #fffde7;
            border: 3px solid #fbc02d;
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 14px;
        }
        .vox-yellow-box h3 {
            margin-top: 0;
            color: #7c2d12;
            font-size: 20px;
        }
        [data-testid="stAudioInput"] {
            border: 3px solid #7e22ce !important;
            border-radius: 12px !important;
            background-color: #f3e8ff !important;
            padding: 8px !important;
        }
        [data-testid="stAudioInput"] button {
            background-color: #7e22ce !important;
            color: #ffffff !important;
        }
        .vox-transcript-box {
            background: #ffffff;
            border: 2px solid #2e7d32;
            border-radius: 8px;
            padding: 12px;
            font-size: 16px;
            color: #0f172a;
            margin-bottom: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "language": "English",
        "transcript": "",
        "reply_text": "",
        "audio_bytes": None,
        "last_screenshot": None,
        "pending_action": None,
        "fill_results": [],
        "used_fallback": False,
        "last_audio_hash": None,
        "whisper_error": None,
        "extractor_used": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def handle_user_utterance(text: str, sites: dict[str, Any], lang_cfg: dict[str, Any]) -> None:
    """Process transcript -> intent/entities -> confirmation or clarifying question."""
    st.session_state.transcript = text
    st.session_state.fill_results = []

    parsed, extractor_used = extract_intent_and_entities(text, sites)
    st.session_state.extractor_used = extractor_used

    target_site = parsed.get("target_site")
    actions = parsed.get("actions", [])

    if not target_site or target_site not in sites:
        st.session_state.pending_action = None
        st.session_state.reply_text = lang_cfg["clarify"]
        st.session_state.audio_bytes = synthesize_tts(lang_cfg["clarify"], lang_cfg)
        return

    site_name = sites[target_site].get("name", target_site)
    has_critical = any(a.get("field") in CRITICAL_FIELDS for a in actions)

    if has_critical or actions:
        st.session_state.pending_action = {"target_site": target_site, "actions": actions}
        readback = format_readback(site_name, actions, lang_cfg)
        st.session_state.reply_text = readback
        st.session_state.audio_bytes = synthesize_tts(readback, lang_cfg)
    else:
        # No entities extracted yet; fill/open portal directly or ask for details
        st.session_state.pending_action = {"target_site": target_site, "actions": []}
        readback = format_readback(site_name, [], lang_cfg)
        st.session_state.reply_text = readback
        st.session_state.audio_bytes = synthesize_tts(readback, lang_cfg)


def main() -> None:
    st.set_page_config(page_title="VoxSeva - Agentic Voice Browser", layout="wide")
    init_session_state()
    inject_custom_css()

    backend_ready, _health = check_backend_health()
    sites = get_portals(backend_ready)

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
            <p>Voice-First Multilingual Agentic Browser for Citizen Services</p>
          </div>
          <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not GEMINI_API_KEY:
        lang_tmp = LANGUAGES[st.session_state.language]
        st.info(f"ℹ️ {lang_tmp['key_notice']}")

    left_col, center_col, right_col = st.columns([1.0, 1.8, 1.2], gap="medium")

    # LEFT PANEL (GREEN)
    with left_col:
        st.markdown('<div class="vox-green-panel">', unsafe_allow_html=True)
        selected_lang = st.selectbox(
            LANGUAGES[st.session_state.language]["language_label"],
            options=list(LANGUAGES.keys()),
            index=list(LANGUAGES.keys()).index(st.session_state.language),
        )
        if selected_lang != st.session_state.language:
            st.session_state.language = selected_lang
            st.rerun()

        lang_cfg = LANGUAGES[st.session_state.language]
        st.markdown(f"<h3>{lang_cfg['portals_heading']}</h3>", unsafe_allow_html=True)

        if not sites:
            st.warning("No portals found in sites.json")
        else:
            for key, info in sites.items():
                kws = ", ".join(info.get("keywords", [])[:4])
                st.markdown(
                    f"""
                    <div class="vox-portal-card">
                      <strong>{info.get('name', key)}</strong><br/>
                      <small>ID: <code>{key}</code></small><br/>
                      <small>Keywords: {kws}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

    # CENTER PANEL (WHITE + YELLOW BOX + PURPLE MIC)
    with center_col:
        st.markdown(
            f'<div class="vox-yellow-box"><h3>{lang_cfg["yellow_box_title"]}</h3>',
            unsafe_allow_html=True,
        )
        if st.session_state.last_screenshot:
            img_bytes = base64.b64decode(st.session_state.last_screenshot)
            st.image(img_bytes, use_container_width=True)
            if st.session_state.used_fallback:
                st.caption("⚠️ External portal unreachable — rendered using local offline mock portal.")
        else:
            st.info(lang_cfg["yellow_box_empty"])
        st.markdown("</div>", unsafe_allow_html=True)

        # Purple Mic (st.audio_input)
        audio_val = st.audio_input(lang_cfg["mic_label"])
        if audio_val is not None:
            raw_audio = audio_val.getvalue()
            audio_hash = hashlib.sha256(raw_audio).hexdigest()
            if audio_hash != st.session_state.last_audio_hash:
                st.session_state.last_audio_hash = audio_hash
                with st.spinner("Transcribing audio..."):
                    transcript_text, err = transcribe_audio_bytes(raw_audio, lang_cfg)
                if transcript_text:
                    st.session_state.whisper_error = None
                    handle_user_utterance(transcript_text, sites, lang_cfg)
                    st.rerun()
                else:
                    st.session_state.whisper_error = err or "Empty transcript"

        if st.session_state.whisper_error:
            st.warning(f"{lang_cfg['whisper_unavailable']} ({st.session_state.whisper_error})")

        # Demo Mode Text Input Fallback
        with st.form("demo_text_form", clear_on_submit=False):
            typed_text = st.text_input(
                lang_cfg["demo_mode_label"],
                placeholder=lang_cfg["demo_placeholder"],
            )
            c1, c2 = st.columns([1, 1])
            submitted = c1.form_submit_button(lang_cfg["send_btn"], use_container_width=True)
            reset_clicked = c2.form_submit_button(lang_cfg["reset_btn"], use_container_width=True)

        if submitted and typed_text.strip():
            handle_user_utterance(typed_text.strip(), sites, lang_cfg)
            st.rerun()

        if reset_clicked:
            try:
                requests.post(f"{BACKEND_URL}/reset", timeout=3)
            except Exception:
                pass
            st.session_state.last_screenshot = None
            st.session_state.pending_action = None
            st.session_state.fill_results = []
            st.session_state.reply_text = ""
            st.session_state.audio_bytes = None
            st.rerun()

    # RIGHT PANEL (GREEN)
    with right_col:
        st.markdown('<div class="vox-green-panel">', unsafe_allow_html=True)
        st.markdown(f"<h3>{lang_cfg['transcript_heading']}</h3>", unsafe_allow_html=True)

        st.markdown(f"**{lang_cfg['heard_label']}:**")
        st.markdown(
            f'<div class="vox-transcript-box">{st.session_state.transcript or "—"}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(f"**{lang_cfg['reply_label']}:**")
        st.markdown(
            f'<div class="vox-transcript-box">{st.session_state.reply_text or "—"}</div>',
            unsafe_allow_html=True,
        )

        if st.session_state.audio_bytes:
            st.audio(st.session_state.audio_bytes, format="audio/mp3", autoplay=True)

        # Confirmation buttons before filling critical values
        if st.session_state.pending_action:
            st.json(st.session_state.pending_action)
            yes_col, no_col = st.columns(2)
            if yes_col.button(lang_cfg["yes_btn"], type="primary", use_container_width=True):
                payload = st.session_state.pending_action
                with st.spinner("Agentic browser filling form..."):
                    res = execute_fill_request(payload)
                site_name = sites.get(payload["target_site"], {}).get("name", payload["target_site"])
                if res.get("status") == "ok":
                    st.session_state.last_screenshot = res.get("latest_screenshot")
                    st.session_state.fill_results = res.get("results", [])
                    st.session_state.used_fallback = bool(res.get("used_fallback", False))
                    msg = lang_cfg["filled_ok"].format(site_name=site_name)
                else:
                    msg = lang_cfg["filled_err"].format(site_name=site_name, err=res.get("error", "Unknown error"))
                st.session_state.pending_action = None
                st.session_state.reply_text = msg
                st.session_state.audio_bytes = synthesize_tts(msg, lang_cfg)
                st.rerun()

            if no_col.button(lang_cfg["no_btn"], use_container_width=True):
                st.session_state.pending_action = None
                st.session_state.reply_text = lang_cfg["cancelled"]
                st.session_state.audio_bytes = synthesize_tts(lang_cfg["cancelled"], lang_cfg)
                st.rerun()

        if st.session_state.fill_results:
            with st.expander("Field Fill Status", expanded=True):
                for item in st.session_state.fill_results:
                    st.write(f"- `{item['field']}` ({item.get('selector')}): **{item['status']}**")

        st.markdown(f"### {lang_cfg['hints_heading']}")
        st.markdown(
            """
            - **Hindi / Hinglish:** `Mujhe pension chahiye, mera naam Rahul Sharma hai, mobile 9876543210`
            - **English:** `I want to complain about a broken streetlight, my name is Anita Das, address 12 Park Street`
            - **Bengali:** `আমার বার্ধক্য ভাতা দরকার, নাম সুমন ঘোষ, মোবাইল 9830012345`
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
