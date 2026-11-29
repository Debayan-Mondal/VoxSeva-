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
    if any(p in t for p in ("stop speaking", "be quiet", "chup", "থামুন", "রুকো")):
        return "stop_speaking"
    if t in ("repeat", "say again", "pardon", "dobara bolo", "আবার বলুন"):
        return "repeat"
    if any(p in t for p in ("speak slowly", "slow down", "dheere bolo", "আস্তে বলুন")):
        return "speak_slowly"
    if any(p in t for p in ("go back", "previous question", "peeche jao", "আগের প্রশ্ন")):
        return "go_back"
    if t in ("help", "madad", "সাহায্য"):
        return "help"
    if any(p in t for p in ("yes, submit", "yes submit", "confirm and submit", "submit now", "हाँ, जमा करें", "হ্যাঁ, জমা দিন")):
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
        "কি ",
        "কেন ",
        "কিভাবে ",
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
    """Detect if the user wants to correct/edit a previously entered field."""
    t = text.lower()
    correction_triggers = (
        "change",
        "correct",
        "edit",
        "update",
        "mistake",
        "wrong",
        "fix",
        "replace",
        "badalna",
        "galat",
        "बदल",
        "गलत",
        "সঠিক",
        "ভুল",
        "পরিবর্তন",
    )
    if not any(tr in t for tr in correction_triggers):
        return False, None

    field_aliases = {
        "mobile": ("phone", "mobile", "number", "मोबाइल", "মোবাইল"),
        "aadhaar": ("aadhaar", "aadhar", "आधार", "আধার"),
        "pan": ("pan", "पैन"),
        "bank_account": ("bank", "account"),
        "ifsc": ("ifsc",),
        "age": ("age", "उम्र", "বয়স"),
        "state": ("state", "राज्य", "রাজ্য"),
        "district": ("district", "जिला", "জেলা"),
        "current_address": ("address", "pata", "पता", "ঠিকানা"),
        "email": ("email", "mail", "ईमेल"),
        "full_name": ("name", "naam", "नाम", "নাম"),
        "first_name": ("first name", "name"),
        "last_name": ("last name", "surname"),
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
    Extract non-sensitive field values from conversational utterances.
    Sensitive fields are intentionally excluded so they are entered manually.
    """
    normalized = normalize_digits(text).strip()
    extracted: dict[str, str] = {}
    schema_by_key = {f["field_key"]: f for f in schema}

    # Email
    if "email" in schema_by_key:
        m = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", normalized)
        if m:
            extracted["email"] = m.group(0)

    # Age
    if "age" in schema_by_key:
        m = re.search(r"(?:age\s*(?:is|:)?|i am|my age is|उम्र|বয়স)\s*(\d{1,3})\b", normalized, re.IGNORECASE)
        if m:
            extracted["age"] = m.group(1)

    # State
    if "state" in schema_by_key:
        m = re.search(r"(?:state\s*(?:is|:)?|live in|from)\s+([A-Za-z\s]{3,30}?)(?=[,.;।]|$|\s+(?:and|district|age)\b)", normalized, re.IGNORECASE)
        if m:
            extracted["state"] = m.group(1).strip()

    # District
    if "district" in schema_by_key:
        m = re.search(r"(?:district\s*(?:is|:)?|जिला|জেলা)\s*([A-Za-z\s]{2,30}?)(?=[,.;।]|$)", normalized, re.IGNORECASE)
        if m:
            extracted["district"] = m.group(1).strip()

    # Name
    name_patterns = [
        r"(?:my name is|name is|i am|name\s*:)\s*([^\n,.;।]+?)(?=\s+(?:hai|and|aur|mobile|phone|email|address|at|age|state|district)\b|[,.;।]|$)",
        r"(?:mera naam|मेरा नाम|naam|नाम)\s*[:\-]?\s*([^\n,.;।]+?)(?=\s+(?:hai|हूँ|है|mobile|मोबाइल|email|address|पता)\b|[,.;।]|$)",
        r"(?:আমার নাম|নাম)\s*[:\-]?\s*([^\n,.;।]+?)(?=\s+(?:মোবাইল|ইমেইল|ঠিকানা|mobile|address|email)\b|[,.;।]|$)",
    ]
    for pat in name_patterns:
        m = re.search(pat, normalized, flags=re.IGNORECASE | re.UNICODE)
        if m:
            full = m.group(1).strip(" :-,.")
            if full and not full.isdigit():
                if "full_name" in schema_by_key:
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
        m = re.search(r"(?:current address|address|pata|पता|ঠিকানা)\s*(?:is|hai|হল|:)?\s*([^\n.;।]+)", normalized, re.IGNORECASE)
        if m:
            addr = m.group(1).strip(" :-,.")
            if addr:
                extracted["current_address"] = addr

    # Direct answer to the currently asked non-sensitive question
    if (
        current_field
        and current_field in schema_by_key
        and not schema_by_key[current_field].get("sensitive")
        and current_field not in extracted
        and len(normalized) <= 120
    ):
        clean_val = re.sub(r"^(?:it is|its|it's|my \w+ is|i live in|i am)\s+", "", normalized, flags=re.IGNORECASE).strip(" .।")
        if clean_val:
            if current_field == "age":
                age_num = re.search(r"\b(\d{1,3})\b", clean_val)
                if age_num:
                    extracted["age"] = age_num.group(1)
            elif current_field in ("first_name", "last_name") and " " in clean_val and "last_name" in schema_by_key:
                parts = clean_val.split()
                extracted["first_name"] = parts[0]
                extracted["last_name"] = " ".join(parts[1:])
            else:
                extracted[current_field] = clean_val

    return extracted
