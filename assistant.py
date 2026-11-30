import json
import os
import re
from pathlib import Path
from typing import Any

import requests

KB_PATH = Path(__file__).with_name("knowledge_base.json")
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"

SENSITIVE_FIELD_KEYS = {
    "aadhaar",
    "pan",
    "mobile",
    "phone",
    "bank_account",
    "ifsc",
    "otp",
    "password",
}

SENSITIVE_WHY_EXPLANATIONS = {
    "aadhaar": "Aadhaar is required to verify unique identity and prevent duplicate benefit claims.",
    "pan": "PAN is required for financial or tax verification on the portal.",
    "mobile": "Your mobile number is needed for application status updates and alerts.",
    "bank_account": "Your bank account number is needed for Direct Benefit Transfer (DBT) payments.",
    "ifsc": "The IFSC code identifies your bank branch for Direct Benefit Transfer.",
    "otp": "An OTP is required by the portal to verify your action.",
    "password": "A password is required by the portal.",
}


def load_knowledge_base() -> dict[str, Any]:
    if not KB_PATH.exists():
        return {}
    try:
        with KB_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("services", {}) if isinstance(data, dict) else {}
    except Exception:
        return {}


def normalize_digits(text: str) -> str:
    return text.translate(str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯", "01234567890123456789"))


def redact_sensitive_from_text(text: str) -> str:
    """Redact potential Aadhaar, PAN, IFSC, or 10-digit mobile numbers from logs/history/prompts."""
    redacted = re.sub(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "[REDACTED-AADHAAR]", text)
    redacted = re.sub(r"\b[A-Z]{5}\d{4}[A-Z]\b", "[REDACTED-PAN]", redacted, flags=re.IGNORECASE)
    redacted = re.sub(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", "[REDACTED-IFSC]", redacted, flags=re.IGNORECASE)
    redacted = re.sub(r"(?:\+91[\s-]?)?[6-9]\d{9}\b", "[REDACTED-MOBILE]", redacted)
    return redacted


def validate_sensitive_value(field_key: str, value: str) -> tuple[bool, str]:
    """Format validation only (not identity verification)."""
    val = value.strip()
    if not val:
        return False, "Value cannot be empty."
    if field_key == "aadhaar":
        digits = re.sub(r"[\s-]", "", val)
        if not re.fullmatch(r"\d{12}", digits):
            return False, "Aadhaar number must be exactly 12 digits."
    elif field_key == "pan":
        if not re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", val.upper()):
            return False, "PAN must follow the 10-character format (e.g., ABCDE1234F)."
    elif field_key in ("mobile", "phone"):
        digits = re.sub(r"[\s\-+]", "", val)
        if digits.startswith("91") and len(digits) == 12:
            digits = digits[2:]
        if not re.fullmatch(r"[6-9]\d{9}", digits):
            return False, "Mobile number must be a valid 10-digit Indian number."
    elif field_key == "ifsc":
        if not re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", val.upper()):
            return False, "IFSC must be 11 characters (e.g., SBIN0001234)."
    elif field_key == "bank_account":
        if not re.fullmatch(r"\d{9,18}", val):
            return False, "Bank account number must be 9 to 18 digits."
    return True, ""


def mask_sensitive_value(field_key: str, value: str) -> str:
    """Mask sensitive values for safe display on the review screen."""
    val = value.strip()
    if not val:
        return "—"
    if field_key in ("password", "otp"):
        return "•" * len(val)
    if len(val) <= 4:
        return "•" * len(val)
    return ("•" * (len(val) - 4)) + val[-4:]


def detect_control_command(text: str) -> str | None:
    """Detect conversational voice control commands."""
    t = text.strip().lower()
    if any(p in t for p in ("stop speaking", "be quiet", "chup", "रुकें", "चुप")):
        return "stop_speaking"
    if t in ("repeat", "say again", "pardon", "dobara bolo", "दोबारा बोलो"):
        return "repeat"
    if any(p in t for p in ("speak slowly", "slow down", "dheere bolo", "धीरे बोलो")):
        return "speak_slowly"
    if any(p in t for p in ("go back", "previous question", "peeche jao", "पीछे जाओ")):
        return "go_back"
    if t in ("help", "madad", "मदद"):
        return "help"
    if any(p in t for p in ("yes, submit", "yes submit", "confirm and submit", "submit now", "हाँ, जमा करें")):
        return "confirm_submit"
    return None


def is_question_or_info_request(text: str) -> bool:
    """Determine whether the user is asking an informational question rather than giving form data."""
    t = text.strip().lower()
    if "?" in t:
        return True
    starters = (
        "what ",
        "who ",
        "when ",
        "where ",
        "why ",
        "how ",
        "is there",
        "can i",
        "am i",
        "eligibility",
        "documents",
        "required",
        "fee",
        "fees",
        "deadline",
        "kya ",
        "kaun ",
        "kaise ",
        "क्या ",
        "कौन ",
        "कैसे ",
    )
    return any(t.startswith(s) or f" {s}" in t for s in starters)


def answer_user_question(
    query: str,
    service_key: str | None,
    sites: dict[str, Any],
    chat_history: list[dict[str, str]],
) -> tuple[str, str]:
    """
    Three-level query fallback:
      Level 1: Local Knowledge Base (knowledge_base.json)
      Level 2: Website-Based Information Retrieval (/retrieve_info)
      Level 3: Gemini API Fallback (no sensitive info sent)
    Returns (answer_text, source_badge).
    """
    safe_query = redact_sensitive_from_text(query)
    kb = load_knowledge_base()
    q_lower = safe_query.lower()

    # Level 1: Local Knowledge Base
    target_services = [service_key] if (service_key and service_key in kb) else list(kb.keys())
    for sk in target_services:
        entry = kb.get(sk, {})
        if any(w in q_lower for w in ("eligib", "who can", "age", "qualify", "पात्र", "योग्य", "যোগ্য")):
            items = "\n".join(f"- {e}" for e in entry.get("eligibility", []))
            if items:
                return f"**{entry.get('title')} — Eligibility:**\n{items}", "Verified Local Knowledge Base"
        if any(w in q_lower for w in ("document", "proof", "paper", "aadhaar", "दस्तावेज़", "কাগজপত্র")):
            items = "\n".join(f"- {d}" for d in entry.get("required_documents", []))
            if items:
                return f"**{entry.get('title')} — Required Documents:**\n{items}", "Verified Local Knowledge Base"
        if any(w in q_lower for w in ("process", "how to apply", "steps", "प्रक्रिया", "পদ্ধতি")):
            proc = entry.get("process")
            if proc:
                return f"**{entry.get('title')} — Application Process:**\n{proc}", "Verified Local Knowledge Base"

        for faq in entry.get("faqs", []):
            faq_tokens = set(re.findall(r"[a-z0-9]{4,}", faq.get("q", "").lower()))
            q_tokens = set(re.findall(r"[a-z0-9]{4,}", q_lower))
            if len(faq_tokens & q_tokens) >= 2:
                return faq["a"], "Verified Local Knowledge Base"

    # Level 2: Website-Based Information Retrieval
    site_cfg = sites.get(service_key, {}) if service_key else {}
    official_url = site_cfg.get("official_url") or site_cfg.get("url")
    if official_url:
        try:
            resp = requests.post(
                f"{BACKEND_URL}/retrieve_info",
                json={"url": official_url, "query": safe_query},
                timeout=6,
            )
            if resp.status_code == 200:
                snippets = resp.json().get("snippets", [])
                if snippets:
                    joined = "\n".join(f"- {s}" for s in snippets)
                    return (
                        f"From official/supported source ({official_url}):\n{joined}",
                        "Retrieved from Official/Supported Website",
                    )
        except Exception:
            pass

    # Level 3: Gemini API Fallback (never send sensitive info)
    if not GEMINI_API_KEY:
        fallback_url = official_url or "https://www.india.gov.in/"
        return (
            f"I could not find a verified answer in the local database or website, and `GEMINI_API_KEY` is not configured. "
            f"Please check the official portal directly: {fallback_url}",
            "Unverified — Official Portal Recommended",
        )

    try:
        recent_ctx = [
            {"role": m["role"], "text": redact_sensitive_from_text(m["text"])}
            for m in chat_history[-4:]
        ]
        prompt = (
            "You are VoxSeva, a helpful citizen-service assistant.\n"
            "Rules:\n"
            "- Clearly distinguish verified facts from general AI explanation.\n"
            "- NEVER invent government schemes, exact fees, deadlines, or official rules.\n"
            "- If unsure, advise checking the official portal.\n"
            f"Service context: {json.dumps(site_cfg.get('name', service_key or 'General Citizen Services'))}\n"
            f"Official URL: {official_url or 'https://www.india.gov.in/'}\n"
            f"Recent conversation: {json.dumps(recent_ctx, ensure_ascii=False)}\n"
            f"Citizen question: {safe_query}\n"
        )
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
        resp = requests.post(
            endpoint,
            params={"key": GEMINI_API_KEY},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=12,
        )
        if resp.status_code == 200:
            data = resp.json()
            ans = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if ans:
                return (
                    f"{ans}\n\n*(AI-generated explanation — please verify official rules at {official_url or 'the official portal'}.)*",
                    "Gemini AI Fallback (Verify Officially)",
                )
    except Exception:
        pass

    return (
        f"I could not verify that information right now. Please refer to the official portal: {official_url or 'https://www.india.gov.in/'}",
        "Fallback — Official Portal Recommended",
    )


def detect_user_language(text: str, current_lang: str = "English") -> str:
    """Detect actual language, preserving preference only for neutral text."""
    if re.search(r"[\u0900-\u097F]", text):
        return "हिन्दी"
    hinglish_cues = ("mujhe", "mera", "meri", "kar do", "chahiye", "hai", "hain", "nahi", "galat", "badalna", "pata", "naam", "kya", "kyun")
    low = text.lower()
    if sum(1 for c in hinglish_cues if re.search(rf"\b{re.escape(c)}\b", low)) >= 1:
        return "हिन्दी"
    english_cues = ("the", "what", "where", "when", "how", "yes", "no", "please", "my ", "i ", "is ", "name")
    if any(c in f" {low} " for c in (f" {c.strip()} " for c in english_cues)):
        return "English"
    if current_lang in ("English", "हिन्दी"):
        return current_lang
    return "English"


INDIAN_STATES_AND_UTS = (
    "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh", "goa",
    "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka", "kerala",
    "madhya pradesh", "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland",
    "odisha", "punjab", "rajasthan", "sikkim", "tamil nadu", "telangana", "tripura",
    "uttar pradesh", "uttarakhand", "west bengal", "delhi", "jammu and kashmir",
    "ladakh", "chandigarh", "puducherry", "andaman and nicobar", "lakshadweep",
)


INDIAN_CITY_STATES = {
    "ahmedabad": "Gujarat",
    "bengaluru": "Karnataka",
    "bangalore": "Karnataka",
    "bhopal": "Madhya Pradesh",
    "chennai": "Tamil Nadu",
    "delhi": "Delhi",
    "guwahati": "Assam",
    "howrah": "West Bengal",
    "hyderabad": "Telangana",
    "jaipur": "Rajasthan",
    "kochi": "Kerala",
    "kolkata": "West Bengal",
    "lucknow": "Uttar Pradesh",
    "mumbai": "Maharashtra",
    "new delhi": "Delhi",
    "patna": "Bihar",
    "pune": "Maharashtra",
    "thiruvananthapuram": "Kerala",
}


def is_location_statement(text: str) -> bool:
    """Identify common location statements so they are not extracted as names."""
    return bool(
        re.search(
            r"\b(?:i\s+am|i'm|we\s+are|we're)\s+(?:from|in|based\s+in|located\s+in)\b|"
            r"^\s*(?:from|located\s+in)\b|मैं\s+.+\s+से\s+हूँ",
            text.strip(),
            re.IGNORECASE,
        )
    )


def extract_state_and_district(text: str) -> tuple[str | None, str | None]:
    """Extract Indian state/UT and district/city if mentioned naturally."""
    low = text.lower()
    found_state = None
    for st_name in sorted(INDIAN_STATES_AND_UTS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(st_name)}\b", low):
            found_state = st_name.title()
            break

    found_district = None
    m = re.search(
        r"(?:district\s*(?:is|:)?|city\s*(?:is|:)?|municipality\s*(?:is|:)?|mera district|मेरा जिला|जिला)\s*([^\n,.;।]+?)(?=\s+(?:hai|है|in)\b|[,.;।]|$)",
        text,
        re.IGNORECASE,
    )
    if m:
        found_district = m.group(1).strip(" .।,")
    elif found_state and "," in text:
        parts = [p.strip(" .।") for p in text.split(",") if p.strip()]
        for p in parts:
            if p.lower() != found_state.lower() and len(p) <= 35:
                found_district = p
                break

    location_match = re.search(
        r"\b(?:i\s+am|i'm|we\s+are|we're)\s+(?:from|in|based\s+in|located\s+in)\s+"
        r"([^\n,.;।]+?)(?=\s+(?:and|but|hai|है|हूँ)\b|[,.;।]|$)|"
        r"^\s*(?:from|located\s+in)\s+([^\n,.;।]+?)(?=\s+(?:and|but|hai|है|हूँ)\b|[,.;।]|$)",
        text,
        re.IGNORECASE,
    )
    if not found_district and location_match:
        location = next((part for part in location_match.groups() if part), "").strip(" .।,")
        mapped_state = INDIAN_CITY_STATES.get(location.lower())
        if mapped_state:
            found_district = location
            found_state = found_state or mapped_state
        elif not found_state and location:
            found_district = location
    return found_state, found_district


def is_valid_email(email: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", email.strip()))


def normalize_spoken_email(text: str, allow_bare_words: bool = False) -> str | None:
    """
    Convert spoken email phrases (e.g. 'oneeka at gmail dot com', 'at the rate',
    'underscore', 'hyphen', 'plus') into a normalized email address.
    Only runs when collecting/correcting email (allow_bare_words=True) or when
    explicit email markers ('@' or 'at ... dot ...') are present.
    """
    raw = text.strip()
    if not raw:
        return None

    # Direct email already present
    direct = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw)
    if direct:
        return direct.group(0).lower()

    low = raw.lower()
    has_spoken_marker = bool(
        re.search(r"\b(?:at\s+the\s+rate(?:\s+of)?|at|एट|ऐट)\b.+\b(?:dot|डॉट)\b", low)
    )
    if not (allow_bare_words or has_spoken_marker):
        return None

    # Strip conversational prefixes without touching the email body
    cleaned = re.sub(
        r"^(?:my\s+email(?:\s+address)?\s+is|email(?:\s+address)?\s+is|it\s+is|its|mera\s+email\s+hai|मेरा\s+ईमेल\s+(?:पता\s+)?(?:है)?)\s*",
        "",
        low,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(r"\s+(?:hai|है)\s*[.।]?$", "", cleaned).strip(" .।,")

    # Convert spoken special characters in email context only
    cleaned = re.sub(r"\b(?:at\s+the\s+rate(?:\s+of)?|एट\s+द\s+रेट)\b", "@", cleaned)
    cleaned = re.sub(r"\b(?:at|एट|ऐट)\b", "@", cleaned)
    cleaned = re.sub(r"\b(?:dot|डॉट)\b", ".", cleaned)
    cleaned = re.sub(r"\b(?:underscore|अंडरस्कोर)\b", "_", cleaned)
    cleaned = re.sub(r"\b(?:hyphen|dash|डैश)\b", "-", cleaned)
    cleaned = re.sub(r"\b(?:plus|प्लस)\b", "+", cleaned)
    cleaned = re.sub(r"\s*([@._+-])\s*", r"\1", cleaned)
    cleaned = cleaned.replace(" ", "")

    if is_valid_email(cleaned):
        return cleaned
    return None


def strip_markdown_for_speech(text: str) -> str:
    """Local plain-text fallback cleaner when Gemini speech formatting is unavailable."""
    out = re.sub(r"```[\s\S]*?```", " ", text)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
    out = re.sub(r"\*([^*]+)\*", r"\1", out)
    out = re.sub(r"^#{1,6}\s*", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*[-•*]\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"[#*_~]", "", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def detect_service_from_text(text: str, sites: dict[str, Any]) -> str | None:
    """Identify target portal from user utterance."""
    lower_text = normalize_digits(text).lower()
    best_site = None
    best_score = 0
    for key, cfg in sites.items():
        kws = cfg.get("keywords", [])
        score = sum(1 for kw in kws if kw.lower() in lower_text)
        if score > best_score:
            best_score = score
            best_site = key
    return best_site


def detect_correction_intent(text: str, schema: list[dict[str, Any]]) -> tuple[bool, str | None]:
    """Detect if the user wants to correct/edit a previously entered field (English, Hindi, Hinglish)."""
    t = text.lower()
    correction_triggers = (
        "change",
        "correct",
        "edit",
        "update",
        "modify",
        "mistake",
        "wrong",
        "fix",
        "replace",
        "badalna",
        "badal",
        "kar do",
        "galat",
        "बदल",
        "अपडेट",
        "गलत",
        "सुधार",
    )
    if not any(tr in t for tr in correction_triggers):
        return False, None

    field_aliases = {
        "mobile": ("phone", "mobile", "number", "मोबाइल", "फोन"),
        "aadhaar": ("aadhaar", "aadhar", "आधार"),
        "pan": ("pan", "पैन"),
        "bank_account": ("bank", "account", "बैंक", "खाता"),
        "ifsc": ("ifsc",),
        "age": ("age", "उम्र", "साल", "आयु"),
        "state": ("state", "राज्य"),
        "district": ("district", "जिला", "ज़िला"),
        "current_address": ("address", "pata", "पता"),
        "email": ("email", "e-mail", "mail", "ईमेल"),
        "full_name": ("name", "naam", "नाम"),
        "first_name": ("first name", "पहला नाम", "प्रथम नाम"),
        "last_name": ("last name", "surname", "family name", "अंतिम नाम", "उपनाम"),
    }
    available_keys = {f["field_key"] for f in schema}
    for key, aliases in field_aliases.items():
        if key in available_keys and any(a in t for a in aliases):
            return True, key
    for f in schema:
        if f["label"].lower() in t:
            return True, f["field_key"]
    return True, None


def extract_non_sensitive_entities(
    text: str,
    schema: list[dict[str, Any]],
    current_field: str | None = None,
) -> dict[str, str]:
    """
    Extract non-sensitive field values from English, Hindi (Devanagari), Hinglish, and Bengali.
    Sensitive fields are intentionally excluded so they are entered manually.
    """
    normalized = normalize_digits(text).strip()
    extracted: dict[str, str] = {}
    schema_by_key = {f["field_key"]: f for f in schema}

    # Email (only when collecting/correcting email or explicit spoken email markers exist)
    if "email" in schema_by_key:
        email_val = normalize_spoken_email(normalized, allow_bare_words=(current_field == "email"))
        if email_val:
            extracted["email"] = email_val

    # Age (English, Hindi, Hinglish, Bengali)
    if "age" in schema_by_key:
        m = re.search(
            r"(?:age\s*(?:is|:)?|i am|my age is|meri age|मेरी उम्र|उम्र|आयु|বয়স)\s*(\d{1,3})\b",
            normalized,
            re.IGNORECASE,
        )
        if m:
            extracted["age"] = m.group(1)

    # Resolve a stated city to its district/city and, where known, its state.
    location_state, location_district = extract_state_and_district(normalized)
    if location_state and "state" in schema_by_key:
        extracted["state"] = location_state
    if location_district and "district" in schema_by_key:
        extracted["district"] = location_district

    # Name (handles 'My first name is Rahul', 'You can call me Rahul', 'My surname is Kundu', 'The family name is Kundu', etc.)
    first_pat = re.search(
        r"(?:my\s+first\s+name\s+is|first\s+name\s+is|you\s+can\s+call\s+me|call\s+me)\s+([^\n,.;।]+?)(?=[,.;।]|$)",
        normalized,
        re.IGNORECASE,
    )
    last_pat = re.search(
        r"(?:my\s+(?:last\s+name|surname|family\s+name)\s+is|(?:the\s+)?(?:last\s+name|surname|family\s+name)\s+is)\s+([^\n,.;।]+?)(?=[,.;।]|$)",
        normalized,
        re.IGNORECASE,
    )
    if first_pat and "first_name" in schema_by_key:
        val = first_pat.group(1).strip(" :-,.")
        if val and not val.isdigit():
            extracted["first_name"] = val
    if last_pat and "last_name" in schema_by_key:
        val = last_pat.group(1).strip(" :-,.")
        if val and not val.isdigit():
            extracted["last_name"] = val

    if "first_name" not in extracted and "last_name" not in extracted:
        name_patterns = [
            r"(?:my name is|name is|i am(?!\s+(?:from|in|at|based|located)\b)|it's|its|name\s*:)\s*([^\n,.;।]+?)(?=\s+(?:hai|and|aur|mobile|phone|email|address|at|age|state|district)\b|[,.;।]|$)",
            r"(?:mera naam|मेरा नाम|naam|नाम)\s*[:\-]?\s*([^\n,.;।]+?)(?=\s+(?:hai|हूँ|है|mobile|मोबाइल|email|address|पता)\b|[,.;।]|$)",
        ]
        for pat in name_patterns:
            m = re.search(pat, normalized, flags=re.IGNORECASE | re.UNICODE)
            if m:
                full = m.group(1).strip(" :-,.")
                if full and not full.isdigit():
                    if current_field == "first_name" and "first_name" in schema_by_key:
                        extracted["first_name"] = full.split()[0]
                    elif current_field == "last_name" and "last_name" in schema_by_key:
                        extracted["last_name"] = full
                    elif "full_name" in schema_by_key:
                        extracted["full_name"] = full
                    else:
                        parts = full.split()
                        if "first_name" in schema_by_key and parts:
                            extracted["first_name"] = parts[0]
                        if "last_name" in schema_by_key and len(parts) > 1:
                            extracted["last_name"] = " ".join(parts[1:])
                    break

    # Address
    if "current_address" in schema_by_key:
        m = re.search(r"(?:current address|address|pata|पता)\s*(?:is|hai|है|:)?\s*([^\n.;।]+)", normalized, re.IGNORECASE)
        if m:
            addr = m.group(1).strip(" :-,.")
            if addr:
                extracted["current_address"] = addr

    # Direct answer to the currently asked non-sensitive question (strip conversational wrappers cleanly)
    if (
        current_field
        and current_field in schema_by_key
        and not schema_by_key[current_field].get("sensitive")
        and current_field not in extracted
        and len(normalized) <= 120
        and not (is_location_statement(normalized) and current_field in ("first_name", "last_name", "full_name"))
        and not (is_location_statement(normalized) and current_field in ("state", "district"))
    ):
        clean_val = re.sub(
            r"^(?:it\s+is|its|it's|you\s+can\s+call\s+me|call\s+me|my\s+(?:first\s+name|last\s+name|surname|family\s+name|name|age|state|district|address)\s+is|(?:the\s+)?family\s+name\s+is|i\s+live\s+in|i\s+am\s+from|i\s+am|mera\s+\w+\s+hai|मेरा\s+\S+\s*)\s*",
            "",
            normalized,
            flags=re.IGNORECASE,
        ).strip(" .।,")
        clean_val = re.sub(r"\s+(?:hai|है|हूँ)\s*$", "", clean_val, flags=re.IGNORECASE).strip(" .।,")
        if clean_val:
            if current_field == "age":
                age_num = re.search(r"\b(\d{1,3})\b", clean_val)
                if age_num:
                    extracted["age"] = age_num.group(1)
            else:
                extracted[current_field] = clean_val

    return extracted
