import html
import re
import uuid
from contextlib import asynccontextmanager
from typing import Any

import requests
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from assistant import validate_sensitive_value
from backend.browser import load_sites, playwright_manager, render_mock_form_html
from backend.graph import determine_next_action, prepare_review, voxseva_graph
from backend.llm import format_speech_text
from backend.state import (
    AgentSubmitRequest,
    AgentTurnRequest,
    AgentTurnResponse,
    CheckboxDecisionRequest,
    DropdownSelectRequest,
    SensitiveSubmitRequest,
    clear_sensitive_vault,
    get_sensitive_keys,
    set_sensitive_value,
)
from backend.tools import prepare_application_review, submit_application


class RetrieveInfoRequest(BaseModel):
    url: str = Field(..., description="Authorized or official website URL")
    query: str = Field(..., description="User question to search for")


class EditFieldRequest(BaseModel):
    session_id: str
    field_key: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await playwright_manager.shutdown()


app = FastAPI(title="VoxSeva LangGraph Agentic Backend", version="3.0.0", lifespan=lifespan)


def _to_turn_response(session_id: str, state: dict[str, Any]) -> AgentTurnResponse:
    p_type = state.get("pending_input_type", "text")
    if p_type not in ("text", "sensitive", "checkbox", "dropdown", "radio", "email_confirm", "review", "submitted", "blocked"):
        p_type = "text"
    pref_lang = state.get("preferred_language") or state.get("language") or "English"
    msg = state.get("assistant_message", "")
    speech_txt = state.get("speech_text") or (format_speech_text(msg, pref_lang) if msg else "")
    paused_summary = [
        {
            "application_id": pid,
            "service": str(pdata.get("selected_service", "")),
            "state": str(pdata.get("application_state", "Paused")),
        }
        for pid, pdata in (state.get("paused_applications") or {}).items()
    ]
    return AgentTurnResponse(
        session_id=session_id,
        application_id=state.get("application_id") or f"APP-{uuid.uuid4().hex[:6].upper()}",
        assistant_message=msg,
        speech_text=speech_txt,
        preferred_language=pref_lang,
        reply_source=state.get("reply_source", ""),
        application_state=state.get("application_state", "Started"),
        selected_service=state.get("selected_service"),
        pending_field_key=state.get("pending_field_key"),
        pending_input_type=p_type,
        pending_options=state.get("pending_options", []),
        pending_checkbox=state.get("pending_checkbox"),
        pending_email_candidate=state.get("pending_email_candidate"),
        collected_data=state.get("collected_data", {}),
        sensitive_fields_provided=get_sensitive_keys(session_id),
        detected_schema=state.get("detected_schema", []),
        missing_fields=state.get("missing_fields", []),
        review_summary=state.get("review_summary", []),
        user_verbal_confirmed=bool(state.get("user_verbal_confirmed", False)),
        submission_status=state.get("submission_status", "Not Started"),
        reference_number=state.get("reference_number"),
        latest_screenshot=state.get("latest_screenshot"),
        used_fallback=bool(state.get("used_fallback", False)),
        security_blocked=bool(state.get("security_blocked", False)),
        security_reason=state.get("security_reason"),
        error_info=state.get("error_info"),
        user_state=state.get("user_state"),
        user_district=state.get("user_district"),
        service_discovery_result=state.get("service_discovery_result"),
        paused_applications_summary=paused_summary,
    )


async def _advance_after_direct_input(session_id: str, extra_ack: str = "") -> AgentTurnResponse:
    config = {"configurable": {"thread_id": session_id}}
    snap = await voxseva_graph.aget_state(config)
    state = dict(snap.values) if snap and snap.values else {"session_id": session_id}

    next_updates = await determine_next_action(state)
    state.update(next_updates)
    if state.get("next_node") == "prepare_review":
        rev_updates = await prepare_review(state)
        state.update(rev_updates)
    elif extra_ack:
        state["assistant_message"] = f"{extra_ack}{state.get('assistant_message', '')}"

    await voxseva_graph.aupdate_state(config, state)
    return _to_turn_response(session_id, state)


@app.get("/health")
async def health() -> dict[str, Any]:
    sites = load_sites()
    return {
        "status": "ok",
        "browser_ready": playwright_manager.is_ready,
        "sites_count": len(sites),
        "engine": "langchain+langgraph",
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
    return HTMLResponse(content=render_mock_form_html(site_key, site), status_code=200)


@app.post("/agent/turn", response_model=AgentTurnResponse)
async def agent_turn(req: AgentTurnRequest) -> AgentTurnResponse:
    config = {"configurable": {"thread_id": req.session_id}}
    result_state = await voxseva_graph.ainvoke(
        {
            "session_id": req.session_id,
            "latest_user_message": req.message,
            "language": req.language,
            "document_consent": req.document_consent,
            "sensitive_fields_provided": get_sensitive_keys(req.session_id),
        },
        config=config,
    )
    return _to_turn_response(req.session_id, result_state)


@app.post("/agent/sensitive")
async def agent_sensitive(req: SensitiveSubmitRequest) -> JSONResponse:
    """Securely store sensitive field in isolated vault (never in LangGraph checkpoint/LLM) and fill form."""
    ok, err = validate_sensitive_value(req.field_key, req.value)
    if not ok:
        return JSONResponse(status_code=400, content={"status": "error", "error": err})

    set_sensitive_value(req.session_id, req.field_key, req.value.strip())
    config = {"configurable": {"thread_id": req.session_id}}
    snap = await voxseva_graph.aget_state(config)
    state = dict(snap.values) if snap and snap.values else {"session_id": req.session_id}

    svc = state.get("selected_service")
    schema = state.get("detected_schema", [])
    fmeta = next((f for f in schema if f["field_key"] == req.field_key), None)
    if svc and fmeta:
        fill_res = await playwright_manager.interact_fields(
            svc,
            [
                {
                    "field_key": req.field_key,
                    "selector": fmeta.get("selector", ""),
                    "input_type": fmeta.get("input_type", "text"),
                    "value": req.value.strip(),
                    "frame_index": int(fmeta.get("frame_index", 0)),
                }
            ],
        )
        await voxseva_graph.aupdate_state(
            config,
            {
                "sensitive_fields_provided": get_sensitive_keys(req.session_id),
                "latest_screenshot": fill_res.get("latest_screenshot") or state.get("latest_screenshot"),
            },
        )

    turn_resp = await _advance_after_direct_input(
        req.session_id,
        extra_ack="Thank you. I have received the information securely. ",
    )
    return JSONResponse(status_code=200, content=turn_resp.model_dump())


@app.post("/agent/checkbox", response_model=AgentTurnResponse)
async def agent_checkbox(req: CheckboxDecisionRequest) -> AgentTurnResponse:
    config = {"configurable": {"thread_id": req.session_id}}
    snap = await voxseva_graph.aget_state(config)
    state = dict(snap.values) if snap and snap.values else {"session_id": req.session_id}

    decisions = dict(state.get("checkbox_decisions", {}))
    decisions[req.field_key] = req.accepted
    svc = state.get("selected_service")
    schema = state.get("detected_schema", [])
    fmeta = next((f for f in schema if f["field_key"] == req.field_key), None)

    shot = state.get("latest_screenshot")
    if svc and fmeta:
        fill_res = await playwright_manager.interact_fields(
            svc,
            [
                {
                    "field_key": req.field_key,
                    "selector": fmeta.get("selector", ""),
                    "input_type": "checkbox",
                    "value": "true" if req.accepted else "false",
                    "frame_index": int(fmeta.get("frame_index", 0)),
                }
            ],
        )
        shot = fill_res.get("latest_screenshot") or shot

    await voxseva_graph.aupdate_state(config, {"checkbox_decisions": decisions, "latest_screenshot": shot})
    return await _advance_after_direct_input(req.session_id)


@app.post("/agent/dropdown", response_model=AgentTurnResponse)
async def agent_dropdown(req: DropdownSelectRequest) -> AgentTurnResponse:
    config = {"configurable": {"thread_id": req.session_id}}
    snap = await voxseva_graph.aget_state(config)
    state = dict(snap.values) if snap and snap.values else {"session_id": req.session_id}

    collected = dict(state.get("collected_data", {}))
    collected[req.field_key] = req.option
    svc = state.get("selected_service")
    schema = state.get("detected_schema", [])
    fmeta = next((f for f in schema if f["field_key"] == req.field_key), None)

    shot = state.get("latest_screenshot")
    if svc and fmeta:
        fill_res = await playwright_manager.interact_fields(
            svc,
            [
                {
                    "field_key": req.field_key,
                    "selector": fmeta.get("selector", ""),
                    "input_type": fmeta.get("input_type", "select"),
                    "value": req.option,
                    "frame_index": int(fmeta.get("frame_index", 0)),
                }
            ],
        )
        shot = fill_res.get("latest_screenshot") or shot

    await voxseva_graph.aupdate_state(config, {"collected_data": collected, "latest_screenshot": shot})
    return await _advance_after_direct_input(req.session_id)


@app.post("/agent/edit", response_model=AgentTurnResponse)
async def agent_edit_field(req: EditFieldRequest) -> AgentTurnResponse:
    config = {"configurable": {"thread_id": req.session_id}}
    snap = await voxseva_graph.aget_state(config)
    state = dict(snap.values) if snap and snap.values else {"session_id": req.session_id}
    schema = state.get("detected_schema", [])
    fmeta = next((f for f in schema if f["field_key"] == req.field_key), None)

    if fmeta and fmeta.get("sensitive"):
        updates = {
            "pending_field_key": req.field_key,
            "pending_input_type": "sensitive",
            "application_state": "Awaiting User Input",
            "user_verbal_confirmed": False,
            "assistant_message": f"Sure, please enter your updated {fmeta['label']} manually in the secure field below.",
        }
    elif fmeta and fmeta.get("input_type") == "checkbox":
        updates = {
            "pending_field_key": req.field_key,
            "pending_input_type": "checkbox",
            "pending_checkbox": {"field_key": req.field_key, "label": fmeta["label"]},
            "application_state": "Awaiting User Input",
            "user_verbal_confirmed": False,
            "assistant_message": f"Do you want '{fmeta['label']}' checked? Please choose Yes or No.",
        }
    elif fmeta and fmeta.get("input_type") in ("select", "radio"):
        updates = {
            "pending_field_key": req.field_key,
            "pending_input_type": "dropdown" if fmeta["input_type"] == "select" else "radio",
            "pending_options": fmeta.get("options", []),
            "application_state": "Collecting Information",
            "user_verbal_confirmed": False,
            "assistant_message": f"Please select a new option for {fmeta['label']}.",
        }
    else:
        updates = {
            "pending_field_key": req.field_key,
            "pending_input_type": "text",
            "application_state": "Collecting Information",
            "user_verbal_confirmed": False,
            "assistant_message": f"Sure, what should I update {req.field_key.replace('_', ' ')} to?",
        }

    await voxseva_graph.aupdate_state(config, updates)
    state.update(updates)
    return _to_turn_response(req.session_id, state)


@app.post("/agent/submit", response_model=AgentTurnResponse)
async def agent_submit(req: AgentSubmitRequest) -> AgentTurnResponse:
    config = {"configurable": {"thread_id": req.session_id}}
    snap = await voxseva_graph.aget_state(config)
    state = dict(snap.values) if snap and snap.values else {"session_id": req.session_id}

    already_submitted = state.get("application_state") == "Submitted"
    result = await submit_application.ainvoke(
        {
            "target_site": state.get("selected_service") or "",
            "user_verbal_confirmed": bool(state.get("user_verbal_confirmed", False)),
            "physical_confirm": req.physical_confirm,
            "already_submitted": already_submitted,
            "used_fallback": bool(state.get("used_fallback", False)),
        }
    )

    if result.get("status") == "submitted":
        summary = prepare_application_review.invoke(
            {
                "session_id": req.session_id,
                "detected_schema": state.get("detected_schema", []),
                "collected_data": state.get("collected_data", {}),
                "checkbox_decisions": state.get("checkbox_decisions", {}),
            }
        )
        updates = {
            "application_state": "Submitted",
            "submission_status": "Submitted",
            "pending_input_type": "submitted",
            "reference_number": result.get("reference_number"),
            "review_summary": summary,
            "latest_screenshot": result.get("latest_screenshot") or state.get("latest_screenshot"),
            "assistant_message": result.get("message", "Application submitted."),
            "error_info": None,
        }
    else:
        updates = {
            "application_state": "Failed",
            "submission_status": "Failed",
            "error_info": result.get("error", "Submission failed."),
            "assistant_message": f"Submission failed: {result.get('error', 'Unknown error')}",
        }

    await voxseva_graph.aupdate_state(config, updates)
    state.update(updates)
    return _to_turn_response(req.session_id, state)


@app.post("/retrieve_info")
async def retrieve_info(request: RetrieveInfoRequest) -> JSONResponse:
    if not request.url.startswith(("http://", "https://")):
        return JSONResponse(status_code=400, content={"status": "error", "snippets": []})
    try:
        resp = requests.get(request.url, timeout=5, headers={"User-Agent": "VoxSeva-Agent/3.0"})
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
        return JSONResponse(status_code=200, content={"status": "ok" if scored else "no_match", "snippets": [s for _, s in scored[:3]]})
    except Exception:
        return JSONResponse(status_code=200, content={"status": "unavailable", "snippets": []})


@app.post("/reset")
async def reset_browser(session_id: str | None = None) -> dict[str, str]:
    if session_id:
        clear_sensitive_vault(session_id)
    await playwright_manager.reset()
    return {"status": "reset"}
