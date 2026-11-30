import datetime
import json
import re
import uuid
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from assistant import mask_sensitive_value, validate_sensitive_value
from backend.browser import load_sites, playwright_manager
from backend.llm import discover_unlisted_service_with_llm
from backend.state import get_sensitive_keys, get_sensitive_value

INDIA_SERVICES_PATH = Path(__file__).resolve().parent.parent / "india_services.json"
_DISCOVERY_CACHE: dict[str, dict[str, Any]] = {}


def load_india_services() -> dict[str, Any]:
    if not INDIA_SERVICES_PATH.exists():
        return {}
    try:
        with INDIA_SERVICES_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# A. Website Inspection Tools
# ---------------------------------------------------------------------------

@tool
async def inspect_website(target_site: str, re_inspect: bool = False) -> dict[str, Any]:
    """Open the selected supported website using Playwright and inspect its page and forms."""
    return await playwright_manager.inspect_site(target_site, re_inspect=re_inspect)


@tool
async def extract_form_fields(target_site: str, re_inspect: bool = False) -> list[dict[str, Any]]:
    """Extract all visible form fields, labels, placeholders, types, required flags, and options."""
    res = await playwright_manager.inspect_site(target_site, re_inspect=re_inspect)
    return res.get("fields", [])


@tool
def inspect_dropdown_options(detected_schema: list[dict[str, Any]], field_key: str) -> dict[str, Any]:
    """Retrieve available dropdown or radio options dynamically from the inspected form schema."""
    for f in detected_schema:
        if f.get("field_key") == field_key:
            return {
                "field_key": field_key,
                "label": f.get("label", field_key),
                "options": f.get("options", []),
            }
    return {"field_key": field_key, "label": field_key, "options": []}


@tool
def inspect_checkbox_options(detected_schema: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify checkboxes, their descriptions, and mandatory/optional status without selecting them."""
    return [
        {
            "field_key": f.get("field_key"),
            "label": f.get("label"),
            "required": bool(f.get("required", False)),
            "selector": f.get("selector", ""),
        }
        for f in detected_schema
        if f.get("input_type") == "checkbox"
    ]


# ---------------------------------------------------------------------------
# B. Conversational Tools
# ---------------------------------------------------------------------------

@tool
def ask_user(field_label: str, field_key: str, sensitive: bool = False, options: list[str] | None = None) -> str:
    """Formulate a single clear question for the user based on field label and sensitivity."""
    if sensitive:
        return (
            f"For your privacy, please enter your {field_label} manually in the secure input field below "
            "instead of speaking it aloud."
        )
    if options:
        return f"Please choose an option for {field_label}: {', '.join(options)}."
    return f"What is your {field_label}?"


@tool
def clarify_user_response(ambiguous_text: str, candidate_fields: list[str] | None = None) -> str:
    """Ask a focused follow-up question when the user's intent or correction target is ambiguous."""
    if candidate_fields:
        readable = ", ".join(c.replace("_", " ") for c in candidate_fields[:5])
        return f"I want to make sure I understood you correctly. Which detail are you referring to ({readable})?"
    return f"Could you clarify what you meant by '{ambiguous_text}'?"


@tool
def handle_user_correction(
    collected_data: dict[str, str],
    field_key: str,
    new_value: str,
) -> dict[str, Any]:
    """Update a previously collected non-sensitive field while preserving all other application data."""
    updated = dict(collected_data)
    old_val = updated.get(field_key)
    updated[field_key] = new_value.strip()
    return {
        "field_key": field_key,
        "old_value": old_val,
        "new_value": updated[field_key],
        "collected_data": updated,
    }


@tool
def request_checkbox_confirmation(field_label: str, required: bool = False) -> str:
    """Explicitly ask the user Yes/No before selecting a checkbox (such as a declaration or consent)."""
    req_note = " (required to submit)" if required else " (optional)"
    return f"Do you confirm and want me to check '{field_label}'{req_note}? Please answer Yes or No."


# ---------------------------------------------------------------------------
# C. Form Interaction Tools
# ---------------------------------------------------------------------------

@tool
async def fill_form_field(
    target_site: str,
    field_key: str,
    selector: str,
    input_type: str,
    value: str,
    frame_index: int = 0,
) -> dict[str, Any]:
    """Fill a text, number, email, date, or textarea input field using Playwright."""
    return await playwright_manager.interact_fields(
        target_site,
        [{"field_key": field_key, "selector": selector, "input_type": input_type, "value": value, "frame_index": frame_index}],
    )


@tool
async def select_dropdown_option(
    target_site: str,
    field_key: str,
    selector: str,
    option_value: str,
    frame_index: int = 0,
) -> dict[str, Any]:
    """Select the user's chosen option in a dropdown and verify the page state."""
    return await playwright_manager.interact_fields(
        target_site,
        [{"field_key": field_key, "selector": selector, "input_type": "select", "value": option_value, "frame_index": frame_index}],
    )


@tool
async def set_checkbox_state(
    target_site: str,
    field_key: str,
    selector: str,
    checked: bool,
    frame_index: int = 0,
) -> dict[str, Any]:
    """Check or uncheck a checkbox strictly based on explicit user Yes/No approval."""
    return await playwright_manager.interact_fields(
        target_site,
        [{"field_key": field_key, "selector": selector, "input_type": "checkbox", "value": "true" if checked else "false", "frame_index": frame_index}],
    )


@tool
async def select_radio_option(
    target_site: str,
    field_key: str,
    selector: str,
    option_value: str,
    frame_index: int = 0,
) -> dict[str, Any]:
    """Select the radio option explicitly chosen by the user."""
    return await playwright_manager.interact_fields(
        target_site,
        [{"field_key": field_key, "selector": selector, "input_type": "radio", "value": option_value, "frame_index": frame_index}],
    )


@tool
def upload_document(document_consent: bool, file_name: str = "") -> dict[str, Any]:
    """Validate explicit user consent before handling any supporting document upload."""
    if not document_consent:
        return {"status": "blocked", "message": "Explicit user permission is required before accessing documents."}
    return {"status": "ready_for_manual_upload", "file_name": file_name}


# ---------------------------------------------------------------------------
# D. Analysis and Validation Tools
# ---------------------------------------------------------------------------

@tool
def analyse_form_requirements(detected_schema: list[dict[str, Any]]) -> dict[str, Any]:
    """Analyse the detected form schema to categorize mandatory, optional, sensitive, checkbox, dropdown, and file fields."""
    mandatory = [f["field_key"] for f in detected_schema if f.get("required") and f.get("input_type") != "file"]
    optional = [f["field_key"] for f in detected_schema if not f.get("required") and f.get("input_type") != "file"]
    sensitive = [f["field_key"] for f in detected_schema if f.get("sensitive")]
    checkboxes = [f["field_key"] for f in detected_schema if f.get("input_type") == "checkbox"]
    dropdowns = [f["field_key"] for f in detected_schema if f.get("input_type") in ("select", "radio")]
    files = [f["field_key"] for f in detected_schema if f.get("input_type") == "file"]
    return {
        "mandatory_fields": mandatory,
        "optional_fields": optional,
        "sensitive_fields": sensitive,
        "checkbox_fields": checkboxes,
        "dropdown_fields": dropdowns,
        "file_fields": files,
    }


@tool
def validate_application_data(
    session_id: str,
    detected_schema: list[dict[str, Any]],
    collected_data: dict[str, str],
    checkbox_decisions: dict[str, bool],
) -> dict[str, Any]:
    """Validate collected non-sensitive, sensitive (from vault), and checkbox data against schema rules."""
    missing: list[str] = []
    invalid: dict[str, str] = {}
    sens_keys = set(get_sensitive_keys(session_id))

    for f in detected_schema:
        fk = f["field_key"]
        itype = f.get("input_type", "text")
        if itype == "file":
            continue
        if itype == "checkbox":
            if f.get("required") and not checkbox_decisions.get(fk, False):
                missing.append(fk)
            continue
        if f.get("sensitive"):
            val = get_sensitive_value(session_id, fk)
            if f.get("required") and fk not in sens_keys:
                missing.append(fk)
            elif val:
                ok, err = validate_sensitive_value(fk, val)
                if not ok:
                    invalid[fk] = err
            continue

        val = collected_data.get(fk, "").strip()
        if f.get("required") and not val:
            missing.append(fk)
        elif val and fk == "email" and not re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", val):
            invalid[fk] = "Email format appears invalid."
        elif val and fk == "age" and (not val.isdigit() or not (1 <= int(val) <= 120)):
            invalid[fk] = "Age must be a valid number between 1 and 120."

    return {"valid": not missing and not invalid, "missing_fields": missing, "invalid_fields": invalid}


@tool
def check_form_completion(
    session_id: str,
    detected_schema: list[dict[str, Any]],
    collected_data: dict[str, str],
    checkbox_decisions: dict[str, bool],
    verified_field_values: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Require actual verified DOM state for every required field."""
    report = validate_application_data.invoke(
        {
            "session_id": session_id,
            "detected_schema": detected_schema,
            "collected_data": collected_data,
            "checkbox_decisions": checkbox_decisions,
        }
    )
    verified = verified_field_values or {}
    missing = list(report["missing_fields"])
    invalid = dict(report["invalid_fields"])
    verified_keys = set(verified)
    for f in detected_schema:
        if not f.get("required"):
            continue
        fk = f["field_key"]
        itype = str(f.get("input_type", "text")).lower()
        if itype == "file":
            missing.append(fk) if fk not in missing else None
            continue
        if itype == "checkbox":
            if not checkbox_decisions.get(fk, False) or verified.get(fk) not in ("true", "checked", "1"):
                missing.append(fk) if fk not in missing else None
            continue
        expected = get_sensitive_value(session_id, fk) if f.get("sensitive") else collected_data.get(fk, "").strip()
        actual = verified.get(fk, "").strip()
        if not expected:
            missing.append(fk) if fk not in missing else None
        elif f.get("sensitive"):
            if actual != "verified":
                invalid[fk] = "The sensitive website value could not be verified."
        elif fk not in verified_keys or actual.lower() != expected.lower():
            invalid[fk] = "The website value could not be verified against the entered value."
    missing = list(dict.fromkeys(missing))
    invalid = {k: v for k, v in invalid.items() if k not in missing}
    return {
        "complete": not missing and not invalid,
        "missing_fields": missing,
        "invalid_fields": invalid,
    }


@tool
def prepare_application_review(
    session_id: str,
    detected_schema: list[dict[str, Any]],
    collected_data: dict[str, str],
    checkbox_decisions: dict[str, bool],
) -> list[dict[str, str]]:
    """Generate a review summary with all sensitive values masked."""
    summary: list[dict[str, str]] = []
    for f in detected_schema:
        fk = f["field_key"]
        itype = f.get("input_type", "text")
        if itype == "file":
            continue
        if itype == "checkbox":
            val = "Checked (Confirmed)" if checkbox_decisions.get(fk) else "Not Checked"
        elif f.get("sensitive"):
            val = mask_sensitive_value(fk, get_sensitive_value(session_id, fk))
        else:
            val = collected_data.get(fk, "—")
        summary.append(
            {
                "field_key": fk,
                "label": f.get("label", fk),
                "value": val,
                "sensitive": "true" if f.get("sensitive") else "false",
            }
        )
    return summary


# ---------------------------------------------------------------------------
# E. Submission Tool (Enforces Dual Confirmation Independently)
# ---------------------------------------------------------------------------

@tool
async def submit_application(
    target_site: str,
    user_verbal_confirmed: bool,
    physical_confirm: bool,
    already_submitted: bool = False,
    used_fallback: bool = False,
    session_id: str = "",
) -> dict[str, Any]:
    """
    Submit the application ONLY after validation passes AND both verbal and physical
    user confirmations have been received. Prevents duplicate submissions.
    """
    if already_submitted:
        return {"status": "failed", "error": "Application has already been submitted (duplicate prevented)."}
    if not user_verbal_confirmed or not physical_confirm:
        return {
            "status": "failed",
            "error": "Both verbal confirmation ('Yes, submit') and clicking 'Confirm and Submit' are required.",
        }

    sites = load_sites()
    site = sites.get(target_site)
    if not site:
        return {"status": "failed", "error": f"Unknown target_site '{target_site}'."}
    if not site.get("automation_permitted", True):
        return {"status": "failed", "error": "Automated submission is not permitted for this portal."}

    is_simulated = bool(site.get("simulated_portal", True) or used_fallback)
    ref_number = f"VS-SIM-{datetime.datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    shot = await playwright_manager.capture_screenshot(session_id)

    return {
        "status": "submitted",
        "simulated": is_simulated,
        "reference_number": ref_number,
        "site_name": site.get("name", target_site),
        "message": (
            f"Simulated submission completed for {site.get('name', target_site)} (Demo Portal). "
            f"Reference Number: {ref_number}"
        ),
        "latest_screenshot": shot,
    }


@tool
def discover_indian_government_service(
    problem_description: str,
    state: str | None = None,
    district_or_city: str | None = None,
    service_category: str | None = None,
) -> dict[str, Any]:
    """
    Discover the right Indian government department, state/municipal or national portal,
    and verified official URL/helpline for any citizen problem or unlisted service.
    Never invents URLs or helpline numbers.
    """
    cache_key = f"{problem_description.strip().lower()}|{(state or '').lower()}|{(district_or_city or '').lower()}"
    if cache_key in _DISCOVERY_CACHE:
        return _DISCOVERY_CACHE[cache_key]

    directory = load_india_services()
    categories = directory.get("categories", {})
    state_portals = directory.get("state_portals", {})
    national_portals = directory.get("national_portals", {})

    prob_low = problem_description.lower()
    matched_entry = None
    matched_cat = service_category
    best_score = 0

    for cat_name, items in categories.items():
        for item in items:
            score = sum(1 for kw in item.get("keywords", []) if kw.lower() in prob_low)
            if score > best_score:
                best_score = score
                matched_entry = item
                matched_cat = cat_name.replace("_", " ").title()

    state_key = (state or "").strip().lower()
    city_key = (district_or_city or "").strip().lower()
    state_info = state_portals.get(state_key, {}).get("general_portal", {}) if state_key else {}
    municipal_info = state_info.get("municipal_examples", {}).get(city_key, {}) if city_key and state_info else {}

    # Determine official URL & portal name from verified directory only
    state_specific_available = False
    portal_name = national_portals.get("cpgrams", {}).get("name", "CPGRAMS (pgportal.gov.in)")
    verified_url = national_portals.get("cpgrams", {}).get("url", "https://pgportal.gov.in/")
    verification_status = "Verified National Portal"

    if municipal_info:
        state_specific_available = True
        portal_name = municipal_info.get("name", portal_name)
        verified_url = municipal_info.get("url", verified_url)
        verification_status = "Verified Municipal Portal"
    elif state_info:
        state_specific_available = True
        is_civic = matched_cat and "civic" in matched_cat.lower()
        portal_name = state_info.get("name", portal_name)
        verified_url = state_info.get("grievance_url" if is_civic else "url", state_info.get("url", verified_url))
        verification_status = "Verified State Portal"
    elif matched_entry and matched_entry.get("national_url"):
        portal_name = matched_entry.get("name", portal_name)
        verified_url = matched_entry["national_url"]
        verification_status = "Verified National Portal"

    # Level 3: Gemini reasoning for unlisted problems (cannot invent URLs/helplines)
    if matched_entry is None:
        llm_info = discover_unlisted_service_with_llm(problem_description, state, district_or_city)
        if llm_info:
            res = {
                "problem_description": problem_description,
                "service_category": llm_info.get("service_category", matched_cat or "Citizen Services"),
                "responsible_department": llm_info.get("responsible_department", "Relevant State / Municipal Authority"),
                "government_level": llm_info.get("government_level", "State" if state else "Central"),
                "state_specific_available": state_specific_available,
                "official_portal_name": portal_name,
                "verified_official_url": verified_url,
                "official_helpline": None,
                "direct_form_filling_supported": False,
                "manual_completion_required": True,
                "verification_status": f"{verification_status} + AI Department Guidance",
                "guidance": llm_info.get("guidance", f"Please submit your request via {verified_url}."),
            }
            _DISCOVERY_CACHE[cache_key] = res
            return res

    direct_key = matched_entry.get("direct_portal_key") if matched_entry else None
    if direct_key not in load_sites():
        direct_key = None
    res = {
        "problem_description": problem_description,
        "service_category": matched_cat or "Citizen Services",
        "responsible_department": (matched_entry or {}).get("department", "Relevant Government / Municipal Department"),
        "government_level": (matched_entry or {}).get("level", "State / Central"),
        "location_required": bool((matched_entry or {}).get("location_required", False)),
        "state_specific_available": state_specific_available,
        "official_portal_name": portal_name,
        "verified_official_url": verified_url,
        "official_helpline": (matched_entry or {}).get("helpline"),
        "direct_form_filling_supported": bool(direct_key),
        "direct_portal_key": direct_key,
        "manual_completion_required": not bool(direct_key),
        "verification_status": verification_status,
        "guidance": (
            f"You can use VoxSeva's supported demo form ({direct_key}) or visit the verified official portal: {verified_url}"
            if direct_key
            else f"VoxSeva cannot auto-submit to this external portal. Please visit the verified official portal: {verified_url}"
        ),
    }
    _DISCOVERY_CACHE[cache_key] = res
    return res


ALL_VOXSEVA_TOOLS = [
    inspect_website,
    extract_form_fields,
    inspect_dropdown_options,
    inspect_checkbox_options,
    ask_user,
    clarify_user_response,
    handle_user_correction,
    request_checkbox_confirmation,
    fill_form_field,
    select_dropdown_option,
    set_checkbox_state,
    select_radio_option,
    upload_document,
    analyse_form_requirements,
    validate_application_data,
    check_form_completion,
    prepare_application_review,
    discover_indian_government_service,
    submit_application,
]
