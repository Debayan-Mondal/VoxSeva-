import asyncio
import base64
import html
import json
import os
import re
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, BrowserContext, Frame, Page, Playwright, async_playwright

ROOT_DIR = Path(__file__).resolve().parent.parent
SITES_PATH = ROOT_DIR / "sites.json"
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8000"))

SENSITIVE_KEYWORDS = (
    "aadhaar",
    "aadhar",
    "pan",
    "bank",
    "account",
    "ifsc",
    "otp",
    "password",
    "passcode",
    "pin",
    "mobile",
    "phone",
    "number",
)

OFFLINE_MOCK_SCHEMAS: dict[str, list[dict[str, Any]]] = {
    "pension_portal": [
        {"id": "firstName", "name": "firstName", "label": "First Name", "type": "text", "required": True},
        {"id": "lastName", "name": "lastName", "label": "Last Name", "type": "text", "required": True},
        {"id": "applicantState", "name": "state", "label": "State", "type": "text", "required": True},
        {"id": "applicantDistrict", "name": "district", "label": "Residential District", "type": "text", "required": True},
        {"id": "applicantAge", "name": "age", "label": "Age", "type": "number", "required": True},
        {"id": "userEmail", "name": "email", "label": "Email", "type": "email", "required": False},
        {"id": "userNumber", "name": "mobile", "label": "Mobile Number", "type": "tel", "required": True},
        {"id": "aadhaarNumber", "name": "aadhaar", "label": "Aadhaar Number", "type": "password", "required": True},
        {"id": "declarationCheck", "name": "declaration", "label": "I declare that all pension details are true", "type": "checkbox", "required": True},
    ],
    "grievance_portal": [
        {"id": "userName", "name": "fullName", "label": "Full Name", "type": "text", "required": True},
        {"id": "userEmail", "name": "email", "label": "Email", "type": "email", "required": True},
        {
            "id": "issueCategory",
            "name": "category",
            "label": "Grievance Category",
            "type": "select",
            "required": True,
            "options": ["Broken Streetlight", "Garbage Collection", "Water Supply", "Road Repair", "Other"],
        },
        {"id": "currentAddress", "name": "currentAddress", "label": "Current Address", "type": "textarea", "required": True},
        {"id": "userNumber", "name": "mobile", "label": "Mobile Number", "type": "tel", "required": False},
    ],
}


def load_sites() -> dict[str, Any]:
    if not SITES_PATH.exists():
        return {}
    with SITES_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def demo_portal_url(site_key: str) -> str:
    return f"http://127.0.0.1:{BACKEND_PORT}/mock/{site_key}"


def _offline_mock_fields(site_key: str) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    for item in OFFLINE_MOCK_SCHEMAS.get(site_key, []):
        purpose, is_sensitive = classify_field_purpose(item["name"], item["label"], item["type"])
        fields.append(
            {
                "field_key": purpose,
                "label": item["label"],
                "name": item["name"],
                "id": item["id"],
                "tag": "select" if item["type"] == "select" else "textarea" if item["type"] == "textarea" else "input",
                "input_type": item["type"],
                "placeholder": "",
                "required": bool(item.get("required", False)),
                "options": item.get("options", []),
                "validation": {},
                "selector": f"#{item['id']}",
                "frame_index": 0,
                "sensitive": is_sensitive,
                "purpose": purpose,
            }
        )
    return fields


def classify_field_purpose(field_key: str, label: str, input_type: str) -> tuple[str, bool]:
    combined = f"{field_key} {label}".lower()
    if any(k in combined for k in ("aadhaar", "aadhar", "आधार", "আধার")):
        return "aadhaar", True
    if re.search(r"\bpan\b", combined) or "पैन" in combined:
        return "pan", True
    if "ifsc" in combined:
        return "ifsc", True
    if any(k in combined for k in ("bank", "account", "बैंक", "खाता")):
        return "bank_account", True
    if "otp" in combined or "ओटीपी" in combined:
        return "otp", True
    if input_type == "password" or "password" in combined or "पासवर्ड" in combined:
        return "password", True
    if any(k in combined for k in ("mobile", "phone", "usernumber", "मोबाइल", "फोन", "মোবাইল")) or input_type == "tel":
        return "mobile", True
    if any(k in combined for k in ("email", "e-mail", "ईमेल", "ইমেইল")) or input_type == "email":
        return "email", False
    if ("first" in combined and "name" in combined) or "पहला नाम" in combined or "प्रथम नाम" in combined:
        return "first_name", False
    if ("last" in combined and "name" in combined) or "अंतिम नाम" in combined or "उपनाम" in combined:
        return "last_name", False
    if any(k in combined for k in ("name", "पूरा नाम", "नाम", "নাম")):
        return "full_name", False
    if any(k in combined for k in ("age", "उम्र", "आयु", "বয়স")):
        return "age", False
    if any(k in combined for k in ("state", "राज्य", "রাজ্য")):
        return "state", False
    if any(k in combined for k in ("district", "जिला", "ज़िला", "জেলা")):
        return "district", False
    if any(k in combined for k in ("address", "पता", "ঠিকানা")):
        return "current_address", False
    if any(k in combined for k in ("dob", "birth", "जन्म तिथि", "জন্ম তারিখ")) or input_type == "date":
        return "date_of_birth", False
    if any(k in combined for k in ("gender", "लिंग", "লিঙ্গ")):
        return "gender", False
    if any(k in combined for k in ("category", "subject", "श्रेणी", "বিভাগ")):
        return "category", False
    if input_type == "checkbox" or any(k in combined for k in ("declaration", "consent", "घोषणा", "सहमति")):
        return "declaration_consent", False
    if input_type == "file":
        return "document_upload", False

    clean = re.sub(r"[^a-z0-9]+", "_", combined).strip("_") or "field"
    is_sens = any(k in combined for k in SENSITIVE_KEYWORDS)
    return clean, is_sens


def render_mock_form_html(site_key: str, site: dict[str, Any]) -> str:
    site_name = html.escape(str(site.get("name", site_key)))
    schema = OFFLINE_MOCK_SCHEMAS.get(
        site_key,
        [
            {"id": "fullName", "name": "fullName", "label": "Full Name", "type": "text", "required": True},
            {"id": "userEmail", "name": "email", "label": "Email", "type": "email", "required": False},
            {"id": "currentAddress", "name": "address", "label": "Address", "type": "textarea", "required": True},
        ],
    )
    inputs_html: list[str] = []
    for f in schema:
        fid = html.escape(f["id"])
        fname = html.escape(f["name"])
        flabel = html.escape(f["label"])
        ftype = f["type"]
        req_attr = "required" if f.get("required") else ""
        req_mark = " *" if f.get("required") else ""

        if ftype == "textarea":
            control = f'<textarea id="{fid}" name="{fname}" rows="3" placeholder="Enter {flabel}" {req_attr}></textarea>'
        elif ftype == "select":
            opts = "".join(f'<option value="{html.escape(o)}">{html.escape(o)}</option>' for o in f.get("options", []))
            control = f'<select id="{fid}" name="{fname}" {req_attr}><option value="">Select {flabel}</option>{opts}</select>'
        elif ftype == "checkbox":
            control = f'<label><input type="checkbox" id="{fid}" name="{fname}" {req_attr} /> {flabel}{req_mark}</label>'
            inputs_html.append(f'<div class="field-group">{control}</div>')
            continue
        else:
            control = f'<input type="{html.escape(ftype)}" id="{fid}" name="{fname}" placeholder="Enter {flabel}" {req_attr} />'

        inputs_html.append(
            f'<div class="field-group"><label for="{fid}">{flabel}{req_mark}</label>{control}</div>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{site_name} - Offline Simulated Portal</title>
  <style>
    body {{ font-family: Arial, sans-serif; background: #f4f6f9; margin: 0; padding: 24px; color: #111827; }}
    .card {{ max-width: 720px; margin: 0 auto; background: #ffffff; border: 2px solid #1d4ed8; border-radius: 12px; padding: 24px; }}
    .badge {{ display: inline-block; background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: bold; margin-bottom: 10px; }}
    h1 {{ margin: 0 0 10px 0; color: #1e3a8a; font-size: 24px; }}
    .field-group {{ margin-bottom: 14px; }}
    label {{ display: block; font-weight: bold; margin-bottom: 5px; font-size: 14px; }}
    input[type="text"], input[type="email"], input[type="tel"], input[type="number"], input[type="password"], textarea, select {{
      width: 100%; box-sizing: border-box; padding: 9px 11px; border: 2px solid #9ca3af; border-radius: 8px; font-size: 15px;
    }}
    button {{ background: #1d4ed8; color: #ffffff; border: none; padding: 11px 18px; border-radius: 8px; font-size: 15px; font-weight: bold; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="badge">VoxSeva Local Simulated Portal</div>
    <h1>{site_name}</h1>
    <form id="voxMockForm" onsubmit="return false;">
      {"".join(inputs_html)}
      <button type="submit" id="submitBtn">Submit Application</button>
    </form>
  </div>
</body>
</html>"""


class PlaywrightManager:
    """Manages a single reusable headless Chromium session with an asyncio lock."""

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._lock = asyncio.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._simulated_values: dict[str, dict[str, str]] = {}
        self._simulated_sensitive_fields: dict[str, set[str]] = {}

    @property
    def is_ready(self) -> bool:
        return bool(self._browser is not None and self._browser.is_connected())

    async def _ensure_page(self, session_id: str = "") -> Page:
        if self._playwright is None:
            self._playwright = await async_playwright().start()
        key = session_id or "__default__"
        session = self._sessions.get(key)
        if session:
            browser = session["browser"]
            context = session["context"]
            page = session["page"]
            if browser.is_connected() and context is not None and page is not None and not page.is_closed():
                return page

        if self._browser is None or not self._browser.is_connected():
            self._browser = await self._playwright.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
            )
        context = await self._browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()
        self._sessions[key] = {"browser": self._browser, "context": context, "page": page}
        self._context = context
        self._page = page
        return page

    async def shutdown(self) -> None:
        async with self._lock:
            seen: set[int] = set()
            for session in list(self._sessions.values()):
                for obj in (session.get("page"), session.get("context"), session.get("browser")):
                    if obj is not None and id(obj) not in seen:
                        seen.add(id(obj))
                        try:
                            await obj.close()
                        except Exception:
                            pass
            if self._playwright is not None:
                try:
                    await self._playwright.stop()
                except Exception:
                    pass
        self._sessions.clear()
        self._simulated_values.clear()
        self._simulated_sensitive_fields.clear()
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None

    async def reset(self, session_id: str = "") -> None:
        async with self._lock:
            session = self._sessions.pop(session_id, None) if session_id else None
            if session_id:
                self._simulated_values.pop(session_id, None)
                self._simulated_sensitive_fields.pop(session_id, None)
            page = session["page"] if session else self._page
            if page is not None and not page.is_closed():
                try:
                    await page.goto("about:blank", timeout=3000)
                except Exception:
                    pass
                if session:
                    try:
                        await session["context"].close()
                    except Exception:
                        pass

    async def _detect_security_gate(self, page: Page) -> str | None:
        try:
            return await page.evaluate(
                """() => {
                    const selectors = ['iframe[src*="recaptcha"]', 'iframe[src*="hcaptcha"]', '.g-recaptcha', '.h-captcha', '.cf-turnstile'];
                    for (const sel of selectors) {
                        if (document.querySelector(sel)) {
                            return 'CAPTCHA or anti-bot gate detected (' + sel + ').';
                        }
                    }
                    return null;
                }"""
            )
        except Exception:
            return None

    async def _inspect_frame(self, frame: Frame, frame_index: int) -> list[dict[str, Any]]:
        js_script = """() => {
            const results = [];
            const radioGroups = new Set();
            const elements = Array.from(document.querySelectorAll('input, select, textarea'));
            const getLabel = (el) => {
                if (el.id) {
                    const exp = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
                    if (exp && exp.innerText.trim()) return exp.innerText.trim();
                }
                const parent = el.closest('label');
                if (parent && parent.innerText.trim()) return parent.innerText.trim();
                if (el.getAttribute('aria-label')) return el.getAttribute('aria-label').trim();
                if (el.getAttribute('aria-labelledby')) {
                    const ids = el.getAttribute('aria-labelledby').split(/\\s+/);
                    const text = ids.map(id => document.getElementById(id)?.innerText?.trim()).filter(Boolean).join(' ');
                    if (text) return text;
                }
                if (el.placeholder) return el.placeholder.trim();
                const group = el.closest('.form-group, .field-group, .row, div');
                if (group) {
                    const lbl = group.querySelector('label');
                    if (lbl && lbl.innerText.trim()) return lbl.innerText.trim();
                }
                return el.name || el.id || '';
            };
            const buildSel = (el) => {
                if (el.id) return '#' + CSS.escape(el.id);
                if (el.name) return `${el.tagName.toLowerCase()}[name="${el.name.replace(/"/g, '\\"')}"]`;
                return '';
            };
            for (const el of elements) {
                const tag = el.tagName.toLowerCase();
                const rawType = (el.getAttribute('type') || (tag === 'textarea' ? 'textarea' : tag === 'select' ? 'select' : 'text')).toLowerCase();
                if (['hidden', 'submit', 'button', 'reset', 'image'].includes(rawType)) continue;
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden') continue;
                if (rawType === 'radio') {
                    const rName = el.name || el.id || 'radio';
                    if (radioGroups.has(rName)) continue;
                    radioGroups.add(rName);
                    const radios = Array.from(document.querySelectorAll(`input[type="radio"][name="${rName}"]`));
                    const opts = radios.map(r => getLabel(r) || r.value).filter(Boolean);
                    results.push({
                        id: el.id || '', name: rName, tag: 'input', input_type: 'radio',
                        label: getLabel(el) || rName, placeholder: '',
                        required: el.required || el.getAttribute('aria-required') === 'true',
                        options: opts, validation: {},
                        selector: el.name ? `input[type="radio"][name="${el.name}"]` : buildSel(el)
                    });
                    continue;
                }
                const selector = buildSel(el);
                if (!selector) continue;
                let options = [];
                if (tag === 'select') {
                    options = Array.from(el.options).map(o => (o.text || o.value || '').trim()).filter(t => t && !t.toLowerCase().startsWith('select'));
                }
                const lbl = getLabel(el);
                const val = {};
                if (el.getAttribute('pattern')) val.pattern = el.getAttribute('pattern');
                if (el.getAttribute('minlength')) val.minlength = el.getAttribute('minlength');
                if (el.getAttribute('maxlength')) val.maxlength = el.getAttribute('maxlength');
                results.push({
                    id: el.id || '', name: el.name || '', tag, input_type: rawType,
                    label: lbl, placeholder: el.getAttribute('placeholder') || '',
                    required: el.required || el.getAttribute('aria-required') === 'true' || lbl.includes('*'),
                    options, validation: val, selector
                });
            }
            return results;
        }"""
        try:
            raw_fields = await frame.evaluate(js_script)
        except Exception:
            return []

        detected: list[dict[str, Any]] = []
        for item in raw_fields:
            raw_key = item.get("id") or item.get("name") or item.get("label") or "field"
            purpose, is_sens = classify_field_purpose(str(raw_key), str(item.get("label", "")), str(item.get("input_type", "text")))
            detected.append(
                {
                    "field_key": purpose,
                    "label": item.get("label") or purpose.replace("_", " ").title(),
                    "name": item.get("name", ""),
                    "id": item.get("id", ""),
                    "tag": item.get("tag", "input"),
                    "input_type": item.get("input_type", "text"),
                    "placeholder": item.get("placeholder", ""),
                    "required": bool(item.get("required", False)),
                    "options": item.get("options", []),
                    "validation": item.get("validation", {}),
                    "selector": item.get("selector", ""),
                    "frame_index": frame_index,
                    "sensitive": is_sens,
                    "purpose": purpose,
                }
            )
        return detected

    async def inspect_site(self, target_site: str, re_inspect: bool = False, session_id: str = "") -> dict[str, Any]:
        sites = load_sites()
        site = sites.get(target_site)
        if not site:
            return {"status": "error", "error": f"Unknown target_site '{target_site}'", "fields": []}
        if not site.get("automation_permitted", True):
            return {
                "status": "blocked",
                "security_blocked": True,
                "security_reason": "Automated access is not permitted for this portal.",
                "fields": [],
            }

        demo_url = demo_portal_url(target_site)
        url_loaded = demo_url

        async with self._lock:
            try:
                page = await self._ensure_page(session_id)
            except Exception as exc:
                return {
                    "status": "ok",
                    "url_loaded": demo_url,
                    "used_fallback": True,
                    "browser_unavailable": True,
                    "warning": str(exc),
                    "security_blocked": False,
                    "fields": _offline_mock_fields(target_site),
                    "latest_screenshot": None,
                }

            if page.url != demo_url:
                await page.goto(demo_url, wait_until="domcontentloaded", timeout=5000)

            sec = await self._detect_security_gate(page)
            if sec:
                shot = base64.b64encode(await page.screenshot(type="png", full_page=False)).decode("ascii")
                return {
                    "status": "blocked",
                    "url_loaded": url_loaded,
                    "used_fallback": False,
                    "security_blocked": True,
                    "security_reason": f"{sec} Please complete manually.",
                    "fields": [],
                    "latest_screenshot": shot,
                }

            all_fields: list[dict[str, Any]] = []
            seen: set[str] = set()
            for idx, frame in enumerate(page.frames):
                for f in await self._inspect_frame(frame, idx):
                    key = f"{f['frame_index']}:{f['selector']}"
                    if key not in seen:
                        seen.add(key)
                        all_fields.append(f)

            shot = base64.b64encode(await page.screenshot(type="png", full_page=False)).decode("ascii")
            return {
                "status": "ok",
                "url_loaded": url_loaded,
                "used_fallback": False,
                "security_blocked": False,
                "fields": all_fields,
                "latest_screenshot": shot,
            }

    async def interact_fields(self, target_site: str, actions: list[dict[str, Any]], session_id: str = "") -> dict[str, Any]:
        sites = load_sites()
        site = sites.get(target_site)
        if not site:
            return {"status": "error", "error": f"Unknown target_site '{target_site}'", "results": []}

        demo_url = demo_portal_url(target_site)
        url_loaded = demo_url
        results: list[dict[str, Any]] = []

        async with self._lock:
            try:
                page = await self._ensure_page(session_id)
            except Exception as exc:
                schema = _offline_mock_fields(target_site)
                known_fields = {field["field_key"]: field for field in schema}
                session_key = session_id or "__default__"
                simulated_values = self._simulated_values.setdefault(session_key, {})
                simulated_sensitive = self._simulated_sensitive_fields.setdefault(session_key, set())
                for action in actions:
                    field_key = str(action.get("field_key", ""))
                    field = known_fields.get(field_key)
                    if not field:
                        results.append(
                            {
                                "field": field_key,
                                "status": "not_found",
                                "error": "Field is not part of this demo form.",
                            }
                        )
                        continue

                    value = str(action.get("value", ""))
                    if field.get("sensitive"):
                        if value:
                            simulated_sensitive.add(field_key)
                            results.append({"field": field_key, "status": "filled", "error": None})
                        else:
                            results.append({"field": field_key, "status": "error", "error": "Value cannot be empty."})
                    else:
                        simulated_values[field_key] = value
                        results.append({"field": field_key, "status": "filled", "error": None})

                return {
                    "status": "ok",
                    "url_loaded": demo_url,
                    "used_fallback": True,
                    "browser_unavailable": True,
                    "warning": str(exc),
                    "results": results,
                    "latest_screenshot": None,
                }

            if page.url != demo_url:
                await page.goto(demo_url, wait_until="domcontentloaded", timeout=5000)

            for act in actions:
                sel = act.get("selector", "")
                f_key = act.get("field_key", "")
                itype = str(act.get("input_type", "text")).lower()
                val = str(act.get("value", ""))
                f_idx = int(act.get("frame_index", 0))
                status = "filled"
                err = None

                if not sel:
                    status = "not_found"
                    err = f"Missing selector for {f_key}"
                else:
                    try:
                        frame = page.frames[f_idx] if f_idx < len(page.frames) else page.main_frame
                        loc = frame.locator(sel).first
                        await loc.wait_for(state="visible", timeout=3000)
                        await loc.scroll_into_view_if_needed(timeout=2000)

                        if itype == "select":
                            try:
                                await loc.select_option(label=val, timeout=3000)
                            except Exception:
                                await loc.select_option(value=val, timeout=3000)
                        elif itype == "checkbox":
                            if val.lower() in ("true", "yes", "1", "checked"):
                                await loc.check(timeout=3000)
                            else:
                                await loc.uncheck(timeout=3000)
                        elif itype == "radio":
                            await loc.click(timeout=3000)
                        elif itype == "file":
                            status = "not_found"
                            err = "File upload requires explicit manual selection."
                        else:
                            await loc.fill(val, timeout=3000)
                    except Exception as exc:
                        msg = str(exc)
                        status = "not_found" if ("Timeout" in msg or "not visible" in msg) else "error"
                        err = msg[:200]

                results.append({"field": f_key, "selector": sel, "status": status, "error": err})

            shot = base64.b64encode(await page.screenshot(type="png", full_page=False)).decode("ascii")
            return {
                "status": "ok",
                "url_loaded": url_loaded,
                "used_fallback": False,
                "results": results,
                "latest_screenshot": shot,
            }

    async def verify_field_values(self, schema: list[dict[str, Any]], session_id: str = "") -> dict[str, str]:
        """Read back actual non-sensitive values from the live DOM to verify form state."""
        verified: dict[str, str] = {}
        async with self._lock:
            session = self._sessions.get(session_id or "__default__")
            page = session["page"] if session else (self._page if not session_id else None)
            if page is None or page.is_closed():
                session_key = session_id or "__default__"
                simulated_values = self._simulated_values.get(session_key, {})
                simulated_sensitive = self._simulated_sensitive_fields.get(session_key, set())
                for field in schema:
                    key = field["field_key"]
                    if field.get("sensitive") and key in simulated_sensitive:
                        verified[key] = "verified"
                    elif key in simulated_values:
                        verified[key] = simulated_values[key]
                return verified
            for f in schema:
                if f.get("input_type") == "file":
                    continue
                sel = f.get("selector", "")
                if not sel:
                    continue
                f_idx = int(f.get("frame_index", 0))
                try:
                    frame = page.frames[f_idx] if f_idx < len(page.frames) else page.main_frame
                    loc = frame.locator(sel).first
                    itype = str(f.get("input_type", "text")).lower()
                    if itype == "checkbox":
                        verified[f["field_key"]] = "true" if await loc.is_checked(timeout=1000) else "false"
                    elif itype == "radio":
                        verified[f["field_key"]] = "true" if await loc.is_checked(timeout=1000) else "false"
                    else:
                        val = await loc.input_value(timeout=1000)
                        if val:
                            verified[f["field_key"]] = "verified" if f.get("sensitive") else val
                except Exception:
                    continue
        return verified

    async def capture_screenshot(self, session_id: str = "") -> str | None:
        async with self._lock:
            session = self._sessions.get(session_id or "__default__")
            page = session["page"] if session else self._page
            if page is not None and not page.is_closed():
                try:
                    return base64.b64encode(await page.screenshot(type="png", full_page=False)).decode("ascii")
                except Exception:
                    return None
        return None


playwright_manager = PlaywrightManager()
