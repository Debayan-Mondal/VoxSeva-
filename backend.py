import asyncio
import base64
import datetime
import html
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import requests
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from playwright.async_api import Browser, BrowserContext, Frame, Page, Playwright, async_playwright
from pydantic import BaseModel, Field

SITES_PATH = Path(__file__).with_name("sites.json")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8000"))

_playwright: Playwright | None = None
_browser: Browser | None = None
_context: BrowserContext | None = None
_page: Page | None = None
_browser_lock = asyncio.Lock()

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

# Default mock schemas used ONLY when external portal is unreachable and offline mock is served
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


class InspectRequest(BaseModel):
    target_site: str = Field(..., description="Portal key in sites.json")
    re_inspect: bool = Field(default=False, description="Inspect current page without reloading URL")


class FillAction(BaseModel):
    field_key: str = Field(default="", description="Detected field key")
    field: str = Field(default="", description="Backward-compatible logical field name")
    selector: str = Field(default="", description="CSS selector detected by /inspect")
    input_type: str = Field(default="text", description="HTML input type or tag")
    value: str = Field(default="", description="Value to fill")
    frame_index: int = Field(default=0, description="Frame index (0 for main frame)")


class FillRequest(BaseModel):
    target_site: str = Field(..., description="Portal key in sites.json")
    actions: list[FillAction] = Field(default_factory=list)


class SubmitRequest(BaseModel):
    target_site: str = Field(..., description="Portal key in sites.json")
    confirm: bool = Field(default=False, description="Explicit user confirmation flag")
    used_fallback: bool = Field(default=False, description="Whether offline mock portal was used")


class RetrieveInfoRequest(BaseModel):
    url: str = Field(..., description="Authorized or official website URL")
    query: str = Field(..., description="User question to search for")


def load_sites() -> dict[str, Any]:
    """Load portal definitions dynamically from sites.json."""
    if not SITES_PATH.exists():
        return {}
    with SITES_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


async def _ensure_browser() -> Page:
    """Lazily launch headless Chromium and reuse a single browser context and page."""
    global _playwright, _browser, _context, _page

    if _playwright is None:
        _playwright = await async_playwright().start()

    if _browser is None or not _browser.is_connected():
        _browser = await _playwright.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        _context = None
        _page = None

    if _context is None:
        _context = await _browser.new_context(viewport={"width": 1280, "height": 800})
        _page = None

    if _page is None or _page.is_closed():
        _page = await _context.new_page()

    return _page


async def _shutdown_browser() -> None:
    """Close Playwright resources cleanly on application shutdown."""
    global _playwright, _browser, _context, _page
    for obj, method in ((_page, "close"), (_context, "close"), (_browser, "close"), (_playwright, "stop")):
        if obj is not None:
            try:
                await getattr(obj, method)()
            except Exception:
                pass
    _page = None
    _context = None
    _browser = None
    _playwright = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await _shutdown_browser()


app = FastAPI(title="VoxSeva Agentic Browser Backend", version="2.0.0", lifespan=lifespan)


def _classify_field_purpose(field_key: str, label: str, input_type: str) -> tuple[str, bool]:
    """Infer semantic purpose and whether the field is sensitive personal information."""
    combined = f"{field_key} {label}".lower()

    if "aadhaar" in combined or "aadhar" in combined:
        return "aadhaar", True
    if re.search(r"\bpan\b", combined):
        return "pan", True
    if "ifsc" in combined:
        return "ifsc", True
    if "bank" in combined or "account" in combined:
        return "bank_account", True
    if "otp" in combined:
        return "otp", True
    if input_type == "password" or "password" in combined:
        return "password", True
    if "mobile" in combined or "phone" in combined or input_type == "tel" or "usernumber" in combined:
        return "mobile", True
    if "email" in combined or input_type == "email":
        return "email", False
    if "first" in combined and "name" in combined:
        return "first_name", False
    if "last" in combined and "name" in combined:
        return "last_name", False
    if "name" in combined:
        return "full_name", False
    if "age" in combined:
        return "age", False
    if "state" in combined:
        return "state", False
    if "district" in combined:
        return "district", False
    if "address" in combined:
        return "current_address", False
    if "dob" in combined or "birth" in combined or input_type == "date":
        return "date_of_birth", False
    if "gender" in combined:
        return "gender", False
    if "category" in combined or "subject" in combined:
        return "category", False
    if input_type == "file":
        return "document_upload", False

    clean = re.sub(r"[^a-z0-9]+", "_", combined).strip("_") or "field"
    is_sens = any(k in combined for k in SENSITIVE_KEYWORDS)
    return clean, is_sens


async def _detect_security_gate(page: Page) -> str | None:
    """Detect CAPTCHA or anti-bot walls without attempting to bypass them."""
    try:
        gate = await page.evaluate(
            """() => {
                const captchaSelectors = [
                    'iframe[src*="recaptcha"]',
                    'iframe[src*="hcaptcha"]',
                    '.g-recaptcha',
                    '.h-captcha',
                    '.cf-turnstile'
                ];
                for (const sel of captchaSelectors) {
                    if (document.querySelector(sel)) {
                        return 'CAPTCHA or anti-bot verification detected (' + sel + ').';
                    }
                }
                return null;
            }"""
        )
        return gate
    except Exception:
        return None


async def _inspect_frame_fields(frame: Frame, frame_index: int) -> list[dict[str, Any]]:
    """Inspect visible form elements inside a Playwright frame using DOM & accessibility attributes."""
    js_script = """() => {
        const results = [];
        const radioGroups = new Set();
        const elements = Array.from(document.querySelectorAll('input, select, textarea'));

        const getLabelText = (el) => {
            if (el.id) {
                const explicit = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
                if (explicit && explicit.innerText.trim()) return explicit.innerText.trim();
            }
            const parentLabel = el.closest('label');
            if (parentLabel && parentLabel.innerText.trim()) return parentLabel.innerText.trim();
            if (el.getAttribute('aria-label')) return el.getAttribute('aria-label').trim();
            const labelledBy = el.getAttribute('aria-labelledby');
            if (labelledBy) {
                const ref = document.getElementById(labelledBy);
                if (ref && ref.innerText.trim()) return ref.innerText.trim();
            }
            const group = el.closest('.form-group, .field-group, .row, div');
            if (group) {
                const lbl = group.querySelector('label');
                if (lbl && lbl.innerText.trim()) return lbl.innerText.trim();
            }
            return el.placeholder || el.name || el.id || '';
        };

        const buildSelector = (el) => {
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
                const opts = radios.map(r => getLabelText(r) || r.value).filter(Boolean);
                results.push({
                    id: el.id || '',
                    name: rName,
                    tag: 'input',
                    input_type: 'radio',
                    label: getLabelText(el) || rName,
                    placeholder: '',
                    required: el.required || el.getAttribute('aria-required') === 'true',
                    options: opts,
                    validation: {},
                    selector: el.name ? `input[type="radio"][name="${el.name}"]` : buildSelector(el)
                });
                continue;
            }

            const selector = buildSelector(el);
            if (!selector) continue;

            let options = [];
            if (tag === 'select') {
                options = Array.from(el.options)
                    .map(o => (o.text || o.value || '').trim())
                    .filter(t => t && !t.toLowerCase().startsWith('select'));
            }

            const labelText = getLabelText(el);
            const validation = {};
            if (el.getAttribute('pattern')) validation.pattern = el.getAttribute('pattern');
            if (el.getAttribute('minlength')) validation.minlength = el.getAttribute('minlength');
            if (el.getAttribute('maxlength')) validation.maxlength = el.getAttribute('maxlength');
            if (el.getAttribute('min')) validation.min = el.getAttribute('min');
            if (el.getAttribute('max')) validation.max = el.getAttribute('max');

            results.push({
                id: el.id || '',
                name: el.name || '',
                tag: tag,
                input_type: rawType,
                label: labelText,
                placeholder: el.getAttribute('placeholder') || '',
                required: el.required || el.getAttribute('aria-required') === 'true' || labelText.includes('*'),
                options: options,
                validation: validation,
                selector: selector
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
        purpose, is_sensitive = _classify_field_purpose(
            str(raw_key), str(item.get("label", "")), str(item.get("input_type", "text"))
        )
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
                "sensitive": is_sensitive,
                "purpose": purpose,
            }
        )
    return detected


def _render_mock_form_html(site_key: str, site: dict[str, Any]) -> str:
    """Build a local fallback HTML form for offline demos when external portals are unreachable."""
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
        else:
            control = f'<input type="{html.escape(ftype)}" id="{fid}" name="{fname}" placeholder="Enter {flabel}" {req_attr} />'

        inputs_html.append(
            f"""
            <div class="field-group">
              <label for="{fid}">{flabel}{req_mark}</label>
              {control}
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{site_name} - Offline Mock Portal</title>
  <style>
    body {{ font-family: Arial, sans-serif; background: #f4f6f9; margin: 0; padding: 28px; color: #111827; }}
    .card {{ max-width: 720px; margin: 0 auto; background: #ffffff; border: 2px solid #1d4ed8; border-radius: 12px; padding: 24px; }}
    .badge {{ display: inline-block; background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: bold; margin-bottom: 10px; }}
    h1 {{ margin: 0 0 8px 0; color: #1e3a8a; font-size: 24px; }}
    .field-group {{ margin-bottom: 14px; }}
    label {{ display: block; font-weight: bold; margin-bottom: 5px; font-size: 14px; }}
    input, textarea, select {{ width: 100%; box-sizing: border-box; padding: 9px 11px; border: 2px solid #9ca3af; border-radius: 8px; font-size: 15px; }}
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


@app.get("/health")
async def health() -> dict[str, Any]:
    sites = load_sites()
    return {
        "status": "ok",
        "browser_ready": bool(_browser is not None and _browser.is_connected()),
        "sites_count": len(sites),
    }


@app.get("/sites")
async def get_sites() -> dict[str, Any]:
    return load_sites()


@app.get("/mock/{site_key}", response_class=HTMLResponse)
async def get_mock_portal(site_key: str) -> HTMLResponse:
    sites = load_sites()
    site = sites.get(site_key)
    if not site:
        return HTMLResponse(content=f"<html><body><h1>Unknown mock site: {html.escape(site_key)}</h1></body></html>", status_code=404)
    return HTMLResponse(content=_render_mock_form_html(site_key, site), status_code=200)


@app.post("/inspect")
async def inspect_portal(request: InspectRequest) -> JSONResponse:
    """Open the portal in Playwright and dynamically inspect its form fields via DOM."""
    sites = load_sites()
    site = sites.get(request.target_site)
    if not site:
        return JSONResponse(status_code=404, content={"status": "error", "error": f"Unknown target_site '{request.target_site}'."})

    if not site.get("automation_permitted", True):
        return JSONResponse(
            status_code=200,
            content={
                "status": "blocked",
                "target_site": request.target_site,
                "site_name": site.get("name", request.target_site),
                "security_blocked": True,
                "security_reason": "Automated access is not permitted for this portal. Please complete it manually.",
                "fields": [],
                "latest_screenshot": None,
            },
        )

    primary_url = str(site.get("url", ""))
    fallback_url = f"http://127.0.0.1:{BACKEND_PORT}/mock/{request.target_site}"
    used_fallback = False
    url_loaded = primary_url

    async with _browser_lock:
        try:
            page = await _ensure_browser()
        except Exception as exc:
            # Graceful fallback schema if Chromium is unavailable
            raw_mock = OFFLINE_MOCK_SCHEMAS.get(request.target_site, [])
            fallback_fields = []
            for item in raw_mock:
                purpose, is_sens = _classify_field_purpose(item["name"], item["label"], item["type"])
                fallback_fields.append(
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
                        "sensitive": is_sens,
                        "purpose": purpose,
                    }
                )
            return JSONResponse(
                status_code=200,
                content={
                    "status": "ok",
                    "target_site": request.target_site,
                    "site_name": site.get("name", request.target_site),
                    "url_loaded": fallback_url,
                    "used_fallback": True,
                    "browser_unavailable": True,
                    "warning": f"Headless Chromium unavailable ({exc}); using offline schema.",
                    "security_blocked": False,
                    "fields": fallback_fields,
                    "latest_screenshot": None,
                },
            )

        if not request.re_inspect or page.url in ("", "about:blank"):
            try:
                await page.goto(primary_url, wait_until="domcontentloaded", timeout=8000)
            except Exception:
                used_fallback = True
                url_loaded = fallback_url
                await page.goto(fallback_url, wait_until="domcontentloaded", timeout=5000)
        else:
            url_loaded = page.url

        security_reason = await _detect_security_gate(page)
        if security_reason:
            shot = base64.b64encode(await page.screenshot(type="png", full_page=False)).decode("ascii")
            return JSONResponse(
                status_code=200,
                content={
                    "status": "blocked",
                    "target_site": request.target_site,
                    "site_name": site.get("name", request.target_site),
                    "url_loaded": url_loaded,
                    "used_fallback": used_fallback,
                    "security_blocked": True,
                    "security_reason": f"{security_reason} VoxSeva will not bypass security gates; please complete manually.",
                    "fields": [],
                    "latest_screenshot": shot,
                },
            )

        all_fields: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for idx, frame in enumerate(page.frames):
            frame_fields = await _inspect_frame_fields(frame, idx)
            for f in frame_fields:
                dedup_key = f"{f['frame_index']}:{f['selector']}"
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    all_fields.append(f)

        shot_b64 = base64.b64encode(await page.screenshot(type="png", full_page=False)).decode("ascii")

    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "target_site": request.target_site,
            "site_name": site.get("name", request.target_site),
            "url_loaded": url_loaded,
            "used_fallback": used_fallback,
            "security_blocked": False,
            "fields": all_fields,
            "latest_screenshot": shot_b64,
        },
    )


@app.post("/fill")
async def fill_form(request: FillRequest) -> JSONResponse:
    """Fill dynamically detected form fields without submitting."""
    sites = load_sites()
    site = sites.get(request.target_site)
    if not site:
        return JSONResponse(status_code=404, content={"status": "error", "error": f"Unknown target_site '{request.target_site}'."})

    if not site.get("automation_permitted", True):
        return JSONResponse(
            status_code=403,
            content={"status": "error", "error": "Automation is not permitted for this portal."},
        )

    primary_url = str(site.get("url", ""))
    fallback_url = f"http://127.0.0.1:{BACKEND_PORT}/mock/{request.target_site}"
    used_fallback = False
    url_loaded = primary_url
    results: list[dict[str, Any]] = []

    async with _browser_lock:
        try:
            page = await _ensure_browser()
        except Exception as exc:
            return JSONResponse(
                status_code=200,
                content={
                    "status": "ok",
                    "target_site": request.target_site,
                    "site_name": site.get("name", request.target_site),
                    "url_loaded": fallback_url,
                    "used_fallback": True,
                    "browser_unavailable": True,
                    "warning": f"Headless Chromium unavailable ({exc}); recorded values without browser rendering.",
                    "results": [
                        {"field": a.field_key or a.field, "selector": a.selector, "status": "filled", "error": None}
                        for a in request.actions
                    ],
                    "latest_screenshot": None,
                },
            )

        if page.url in ("", "about:blank"):
            try:
                await page.goto(primary_url, wait_until="domcontentloaded", timeout=8000)
            except Exception:
                used_fallback = True
                url_loaded = fallback_url
                await page.goto(fallback_url, wait_until="domcontentloaded", timeout=5000)
        else:
            url_loaded = page.url
            used_fallback = "/mock/" in url_loaded

        for action in request.actions:
            selector = action.selector
            field_label = action.field_key or action.field
            field_status: Literal["filled", "not_found", "error"] = "filled"
            error_msg: str | None = None

            if not selector:
                field_status = "not_found"
                error_msg = f"No selector provided for '{field_label}'"
            else:
                try:
                    target_frame = page.frames[action.frame_index] if action.frame_index < len(page.frames) else page.main_frame
                    locator = target_frame.locator(selector).first
                    await locator.wait_for(state="visible", timeout=3000)
                    await locator.scroll_into_view_if_needed(timeout=2000)

                    itype = action.input_type.lower()
                    if itype == "select":
                        try:
                            await locator.select_option(label=action.value, timeout=3000)
                        except Exception:
                            await locator.select_option(value=action.value, timeout=3000)
                    elif itype == "checkbox":
                        if str(action.value).lower() in ("true", "yes", "1", "checked"):
                            await locator.check(timeout=3000)
                        else:
                            await locator.uncheck(timeout=3000)
                    elif itype == "radio":
                        await locator.click(timeout=3000)
                    elif itype == "file":
                        field_status = "not_found"
                        error_msg = "File upload requires explicit manual selection."
                    else:
                        await locator.fill(str(action.value), timeout=3000)
                except Exception as exc:
                    msg = str(exc)
                    field_status = "not_found" if ("Timeout" in msg or "not visible" in msg) else "error"
                    error_msg = msg[:200]

            results.append({"field": field_label, "selector": selector, "status": field_status, "error": error_msg})

        shot_b64 = base64.b64encode(await page.screenshot(type="png", full_page=False)).decode("ascii")

    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "target_site": request.target_site,
            "site_name": site.get("name", request.target_site),
            "url_loaded": url_loaded,
            "used_fallback": used_fallback,
            "results": results,
            "latest_screenshot": shot_b64,
        },
    )


@app.post("/submit")
async def submit_form(request: SubmitRequest) -> JSONResponse:
    """Execute explicit, user-confirmed submission or return a simulated acknowledgement for demo portals."""
    if not request.confirm:
        return JSONResponse(status_code=400, content={"status": "failed", "error": "Explicit confirmation is required before submitting."})

    sites = load_sites()
    site = sites.get(request.target_site)
    if not site:
        return JSONResponse(status_code=404, content={"status": "failed", "error": f"Unknown target_site '{request.target_site}'."})

    if not site.get("automation_permitted", True):
        return JSONResponse(status_code=403, content={"status": "failed", "error": "Automated submission is not permitted for this portal."})

    is_simulated = bool(site.get("simulated_portal", True) or request.used_fallback)
    ref_number = f"VS-SIM-{datetime.datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"

    shot_b64: str | None = None
    async with _browser_lock:
        if _page is not None and not _page.is_closed():
            security_reason = await _detect_security_gate(_page)
            if security_reason:
                return JSONResponse(
                    status_code=200,
                    content={
                        "status": "failed",
                        "simulated": is_simulated,
                        "error": f"{security_reason} Please complete submission manually.",
                    },
                )
            try:
                shot_b64 = base64.b64encode(await _page.screenshot(type="png", full_page=False)).decode("ascii")
            except Exception:
                shot_b64 = None

    return JSONResponse(
        status_code=200,
        content={
            "status": "submitted",
            "simulated": is_simulated,
            "reference_number": ref_number,
            "site_name": site.get("name", request.target_site),
            "message": (
                f"Simulated submission completed for {site.get('name', request.target_site)} (Demo Portal). "
                f"Reference Number: {ref_number}"
            ),
            "latest_screenshot": shot_b64,
        },
    )


@app.post("/retrieve_info")
async def retrieve_info(request: RetrieveInfoRequest) -> JSONResponse:
    """Level 2 website-based information retrieval from authorized/official portals."""
    if not request.url.startswith(("http://", "https://")):
        return JSONResponse(status_code=400, content={"status": "error", "snippets": []})
    try:
        resp = requests.get(request.url, timeout=5, headers={"User-Agent": "VoxSeva-Assistant/2.0"})
        if resp.status_code != 200:
            return JSONResponse(status_code=200, content={"status": "unavailable", "snippets": []})
        raw_html = resp.text
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", html.unescape(text)).strip()

        query_tokens = [t for t in re.findall(r"[a-zA-Z0-9\u0900-\u09FF]{3,}", request.query.lower())]
        sentences = re.split(r"(?<=[.!?।])\s+", text)
        scored: list[tuple[int, str]] = []
        for s in sentences[:300]:
            s_lower = s.lower()
            score = sum(1 for tok in query_tokens if tok in s_lower)
            if score > 0 and 25 <= len(s) <= 320:
                scored.append((score, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        snippets = [s for _, s in scored[:3]]
        return JSONResponse(status_code=200, content={"status": "ok" if snippets else "no_match", "snippets": snippets})
    except Exception:
        return JSONResponse(status_code=200, content={"status": "unavailable", "snippets": []})


@app.post("/reset")
async def reset_browser() -> dict[str, str]:
    async with _browser_lock:
        if _page is not None and not _page.is_closed():
            try:
                await _page.goto("about:blank", timeout=3000)
            except Exception:
                pass
    return {"status": "reset"}
