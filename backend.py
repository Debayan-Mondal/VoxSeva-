import asyncio
import base64
import html
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright
from pydantic import BaseModel, Field

SITES_PATH = Path(__file__).with_name("sites.json")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8000"))

_playwright: Playwright | None = None
_browser: Browser | None = None
_context: BrowserContext | None = None
_page: Page | None = None
_browser_lock = asyncio.Lock()


class FillAction(BaseModel):
    field: str = Field(..., description="Logical field key defined in sites.json field_map")
    value: str = Field(..., description="Value to fill into the form field")


class FillRequest(BaseModel):
    target_site: str = Field(..., description="Portal key in sites.json")
    actions: list[FillAction] = Field(default_factory=list)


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
            args=[
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
            ],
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
    try:
        if _page is not None and not _page.is_closed():
            await _page.close()
    except Exception:
        pass
    try:
        if _context is not None:
            await _context.close()
    except Exception:
        pass
    try:
        if _browser is not None:
            await _browser.close()
    except Exception:
        pass
    try:
        if _playwright is not None:
            await _playwright.stop()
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


app = FastAPI(title="VoxSeva Agentic Browser Backend", version="1.0.0", lifespan=lifespan)


def _render_mock_form_html(site_key: str, site: dict[str, Any]) -> str:
    """Build a local fallback HTML form matching the exact CSS selectors in sites.json."""
    site_name = html.escape(str(site.get("name", site_key)))
    field_map: dict[str, str] = site.get("field_map", {})

    inputs_html: list[str] = []
    for field_key, selector in field_map.items():
        clean_id = selector.lstrip("#") if selector.startswith("#") else field_key
        label_text = html.escape(field_key.replace("_", " ").title())
        is_textarea = "address" in field_key.lower()
        if is_textarea:
            control = (
                f'<textarea id="{html.escape(clean_id)}" name="{html.escape(field_key)}" '
                f'rows="3" placeholder="Enter {label_text}"></textarea>'
            )
        else:
            input_type = "email" if "email" in field_key.lower() else "text"
            control = (
                f'<input type="{input_type}" id="{html.escape(clean_id)}" '
                f'name="{html.escape(field_key)}" placeholder="Enter {label_text}" />'
            )
        inputs_html.append(
            f"""
            <div class="field-group">
              <label for="{html.escape(clean_id)}">{label_text}</label>
              {control}
            </div>
            """
        )

    fields_block = "\n".join(inputs_html)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{site_name} - Offline Mock Portal</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      background: #f4f6f9;
      margin: 0;
      padding: 32px;
      color: #111827;
    }}
    .card {{
      max-width: 720px;
      margin: 0 auto;
      background: #ffffff;
      border: 2px solid #1d4ed8;
      border-radius: 12px;
      padding: 28px;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.08);
    }}
    .badge {{
      display: inline-block;
      background: #fef3c7;
      color: #92400e;
      border: 1px solid #f59e0b;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: bold;
      margin-bottom: 10px;
    }}
    h1 {{
      margin: 0 0 8px 0;
      color: #1e3a8a;
      font-size: 26px;
    }}
    p.subtitle {{
      margin: 0 0 22px 0;
      color: #4b5563;
      font-size: 14px;
    }}
    .field-group {{
      margin-bottom: 16px;
    }}
    label {{
      display: block;
      font-weight: bold;
      margin-bottom: 6px;
      font-size: 15px;
    }}
    input, textarea {{
      width: 100%;
      box-sizing: border-box;
      padding: 10px 12px;
      border: 2px solid #9ca3af;
      border-radius: 8px;
      font-size: 16px;
      background: #ffffff;
      color: #111827;
    }}
    input:focus, textarea:focus {{
      outline: none;
      border-color: #2563eb;
      background: #eff6ff;
    }}
    .actions {{
      margin-top: 22px;
      display: flex;
      gap: 12px;
      align-items: center;
    }}
    button {{
      background: #1d4ed8;
      color: #ffffff;
      border: none;
      padding: 12px 20px;
      border-radius: 8px;
      font-size: 15px;
      font-weight: bold;
      cursor: not-allowed;
      opacity: 0.75;
    }}
    .note {{
      font-size: 13px;
      color: #374151;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="badge">VoxSeva Local Offline Mock Portal</div>
    <h1>{site_name}</h1>
    <p class="subtitle">Demo fallback form (auto-served when external portal is unreachable). Filling only — never auto-submitted.</p>
    <form onsubmit="return false;">
      {fields_block}
      <div class="actions">
        <button type="button" disabled>Submit (Review Required)</button>
        <span class="note">Citizen must review and approve before submission.</span>
      </div>
    </form>
  </div>
</body>
</html>
"""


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
        return HTMLResponse(
            content=f"<html><body><h1>Unknown mock site: {html.escape(site_key)}</h1></body></html>",
            status_code=404,
        )
    return HTMLResponse(content=_render_mock_form_html(site_key, site), status_code=200)


@app.post("/fill")
async def fill_form(request: FillRequest) -> JSONResponse:
    sites = load_sites()
    site = sites.get(request.target_site)
    if not site:
        return JSONResponse(
            status_code=404,
            content={
                "status": "error",
                "error": f"Unknown target_site '{request.target_site}'.",
                "target_site": request.target_site,
                "results": [],
                "screenshots": [],
                "latest_screenshot": None,
            },
        )

    field_map: dict[str, str] = site.get("field_map", {})
    primary_url: str = str(site.get("url", ""))
    fallback_url: str = f"http://127.0.0.1:{BACKEND_PORT}/mock/{request.target_site}"
    used_fallback = False
    url_loaded = primary_url

    results: list[dict[str, Any]] = []
    screenshots: list[str] = []

    async with _browser_lock:
        try:
            page = await _ensure_browser()
        except Exception as exc:
            # Graceful fallback when Chromium is disabled or unavailable in low-storage environments
            fallback_results = [
                {
                    "field": a.field,
                    "selector": field_map.get(a.field),
                    "value": a.value,
                    "status": "filled" if a.field in field_map else "not_found",
                    "error": None if a.field in field_map else f"Field '{a.field}' is not mapped in sites.json",
                }
                for a in request.actions
            ]
            return JSONResponse(
                status_code=200,
                content={
                    "status": "ok",
                    "target_site": request.target_site,
                    "site_name": site.get("name", request.target_site),
                    "url_loaded": fallback_url,
                    "used_fallback": True,
                    "browser_unavailable": True,
                    "warning": f"Headless Chromium unavailable ({exc}); returned dry-run field mapping.",
                    "results": fallback_results,
                    "screenshots": [],
                    "latest_screenshot": None,
                },
            )

        try:
            await page.goto(primary_url, wait_until="domcontentloaded", timeout=8000)
        except Exception:
            try:
                used_fallback = True
                url_loaded = fallback_url
                await page.goto(fallback_url, wait_until="domcontentloaded", timeout=5000)
            except Exception as fallback_exc:
                return JSONResponse(
                    status_code=502,
                    content={
                        "status": "error",
                        "error": f"Failed to load both primary and fallback URLs: {fallback_exc}",
                        "target_site": request.target_site,
                        "url_loaded": url_loaded,
                        "used_fallback": used_fallback,
                        "results": [],
                        "screenshots": [],
                        "latest_screenshot": None,
                    },
                )

        if not request.actions:
            try:
                png_bytes = await page.screenshot(type="png", full_page=False)
                screenshots.append(base64.b64encode(png_bytes).decode("ascii"))
            except Exception:
                pass

        for action in request.actions:
            selector = field_map.get(action.field)
            field_status: Literal["filled", "not_found", "error"] = "filled"
            error_msg: str | None = None

            if not selector:
                field_status = "not_found"
                error_msg = f"Field '{action.field}' is not mapped in sites.json"
            else:
                try:
                    locator = page.locator(selector).first
                    await locator.wait_for(state="visible", timeout=3000)
                    await locator.scroll_into_view_if_needed(timeout=2000)
                    await locator.fill(str(action.value), timeout=3000)
                except Exception as exc:
                    msg = str(exc)
                    if "Timeout" in msg or "waiting for selector" in msg or "not visible" in msg:
                        field_status = "not_found"
                    else:
                        field_status = "error"
                    error_msg = msg[:240]

            try:
                png_bytes = await page.screenshot(type="png", full_page=False)
                screenshots.append(base64.b64encode(png_bytes).decode("ascii"))
            except Exception as shot_exc:
                if error_msg is None:
                    error_msg = f"Screenshot failed: {shot_exc}"

            results.append(
                {
                    "field": action.field,
                    "selector": selector,
                    "value": action.value,
                    "status": field_status,
                    "error": error_msg,
                }
            )

    latest_screenshot = screenshots[-1] if screenshots else None
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "target_site": request.target_site,
            "site_name": site.get("name", request.target_site),
            "url_loaded": url_loaded,
            "used_fallback": used_fallback,
            "results": results,
            "screenshots": screenshots,
            "latest_screenshot": latest_screenshot,
        },
    )


@app.post("/reset")
async def reset_browser() -> dict[str, str]:
    async with _browser_lock:
        if _page is not None and not _page.is_closed():
            try:
                await _page.goto("about:blank", timeout=3000)
            except Exception:
                pass
    return {"status": "reset"}
