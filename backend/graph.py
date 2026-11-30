import uuid
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from assistant import (
    SENSITIVE_WHY_EXPLANATIONS,
    answer_user_question,
    detect_control_command,
    detect_correction_intent,
    detect_service_from_text,
    detect_user_language,
    extract_non_sensitive_entities,
    extract_state_and_district,
    is_question_or_info_request,
    is_location_statement,
    is_valid_email,
    normalize_spoken_email,
    redact_sensitive_from_text,
)
from backend.browser import load_sites, playwright_manager
from backend.llm import (
    LLM_MODEL,
    extract_field_with_llm,
    format_speech_text,
    generate_assistant_response_with_llm,
    reason_with_langchain_llm,
)
from backend.state import VoxSevaAgentState, get_sensitive_keys, get_sensitive_value
from backend.tools import (
    analyse_form_requirements,
    ask_user,
    check_form_completion,
    clarify_user_response,
    discover_indian_government_service,
    handle_user_correction,
    inspect_checkbox_options,
    inspect_dropdown_options,
    prepare_application_review,
    request_checkbox_confirmation,
)

MAX_AGENT_ITERATIONS = 8
MAX_FIELD_RETRIES = 2
_checkpointer = MemorySaver()


def _build_form_progress(state: VoxSevaAgentState) -> dict[str, Any]:
    """Summarize completion state without exposing values, especially sensitive ones."""
    verified = state.get("verified_field_values", {})
    collected = state.get("collected_data", {})
    sensitive_provided = set(state.get("sensitive_fields_provided", []))
    decisions = state.get("checkbox_decisions", {})
    field_statuses: dict[str, str] = {}
    required_total = 0
    required_verified = 0

    for field in state.get("detected_schema", []):
        key = field["field_key"]
        required = bool(field.get("required")) and field.get("input_type") != "file"
        if required:
            required_total += 1

        if field.get("input_type") == "checkbox":
            is_verified = bool(decisions.get(key)) and verified.get(key) in ("true", "checked", "1")
        elif field.get("sensitive"):
            is_verified = verified.get(key) == "verified"
        else:
            expected = str(collected.get(key, "")).strip()
            is_verified = bool(expected) and verified.get(key, "").strip().lower() == expected.lower()

        if is_verified:
            status = "verified"
            if required:
                required_verified += 1
        elif field.get("sensitive") and key in sensitive_provided:
            status = "provided_unverified"
        elif required:
            status = "needs_input"
        else:
            status = "optional"
        field_statuses[key] = status

    return {
        "required_total": required_total,
        "required_verified": required_verified,
        "required_remaining": required_total - required_verified,
        "fields": field_statuses,
    }


def _msg(lang: str, en: str, hi: str) -> str:
    return hi if lang == "हिन्दी" else en


def _build_state_summary(state: VoxSevaAgentState) -> dict[str, Any]:
    """Minimal, non-sensitive summary passed to the LangChain LLM reasoning engine."""
    return {
        "selected_service": state.get("selected_service"),
        "application_state": state.get("application_state"),
        "pending_field_key": state.get("pending_field_key"),
        "pending_input_type": state.get("pending_input_type"),
        "pending_options": state.get("pending_options", []),
        "form_progress": _build_form_progress(state),
        "missing_fields": state.get("missing_fields", []),
        "schema_fields": [
            {
                "field_key": f["field_key"],
                "label": f["label"],
                "input_type": f["input_type"],
                "required": f.get("required", False),
                "sensitive": f.get("sensitive", False),
                "options": f.get("options", []),
            }
            for f in state.get("detected_schema", [])
        ],
        "available_services": list(load_sites().keys()),
    }


# ---------------------------------------------------------------------------
# LangGraph Nodes
# ---------------------------------------------------------------------------

async def understand_user_request(state: VoxSevaAgentState) -> dict[str, Any]:
    """Central entry node: uses LangChain LLM + deterministic priority rules (Corrections first!)."""
    raw_msg = state.get("latest_user_message", "").strip()
    safe_msg = redact_sensitive_from_text(raw_msg)
    history = list(state.get("conversation_history", []))
    history.append({"role": "user", "text": safe_msg})

    app_id = state.get("application_id") or f"APP-{uuid.uuid4().hex[:6].upper()}"
    sites = load_sites()
    schema = state.get("detected_schema", [])
    pending_fk = state.get("pending_field_key")
    pending_type = state.get("pending_input_type", "text")
    pref_lang = detect_user_language(raw_msg, state.get("preferred_language") or state.get("language") or "English")

    # Guard: already submitted
    if state.get("application_state") == "Submitted":
        return {
            "application_id": app_id,
            "conversation_history": history,
            "current_intent": "already_submitted",
            "assistant_message": (
                f"Application {app_id} is already submitted (Ref: {state.get('reference_number')}). "
                "Click 'New Application' to start another one."
            ),
            "next_node": "update_application_status",
        }

    # Voice control commands
    cmd = detect_control_command(raw_msg)
    if cmd == "stop_speaking":
        return {
            "application_id": app_id,
            "conversation_history": history,
            "current_intent": "stop_speaking",
            "assistant_message": "Speech stopped. I am listening whenever you are ready.",
            "next_node": "update_application_status",
        }
    if cmd == "repeat":
        return {
            "application_id": app_id,
            "conversation_history": history,
            "current_intent": "repeat",
            "assistant_message": state.get("assistant_message") or "Nothing to repeat yet.",
            "next_node": "update_application_status",
        }
    if cmd == "help":
        return {
            "application_id": app_id,
            "conversation_history": history,
            "current_intent": "help",
            "assistant_message": (
                "Name a service (Old Age Pension or Civic Grievance), answer one question at a time, "
                "ask about eligibility or documents, or say 'change my age' / 'go back' anytime."
            ),
            "next_node": "update_application_status",
        }
    if cmd == "go_back":
        q_hist = list(state.get("question_history", []))
        if q_hist:
            prev_fk = q_hist.pop()
            collected = dict(state.get("collected_data", {}))
            collected.pop(prev_fk, None)
            label = next((f["label"] for f in schema if f["field_key"] == prev_fk), prev_fk.replace("_", " ").title())
            return {
                "application_id": app_id,
                "conversation_history": history,
                "question_history": q_hist,
                "collected_data": collected,
                "pending_field_key": prev_fk,
                "pending_input_type": "text",
                "current_intent": "go_back",
                "assistant_message": f"Going back. What is your {label}?",
                "next_node": "update_application_status",
            }
        return {
            "application_id": app_id,
            "conversation_history": history,
            "current_intent": "go_back",
            "assistant_message": "We are at the start. Which government service do you need?",
            "next_node": "update_application_status",
        }
    if cmd == "confirm_submit":
        if state.get("application_state") in ("Ready for Review", "Awaiting Confirmation"):
            return {
                "application_id": app_id,
                "conversation_history": history,
                "user_verbal_confirmed": True,
                "application_state": "Awaiting Confirmation",
                "pending_input_type": "review",
                "current_intent": "confirm_submit",
                "assistant_message": "Verbal confirmation received. Now click 'Confirm and Submit' to complete submission.",
                "next_node": "await_user_confirmation",
            }
        return {
            "application_id": app_id,
            "conversation_history": history,
            "current_intent": "confirm_submit",
            "assistant_message": "Please complete all required fields before confirming submission.",
            "next_node": "update_application_status",
        }

    # Ask LangChain LLM central brain for structured reasoning (with deterministic fallback)
    summary = _build_state_summary(state)
    decision, source_tag = reason_with_langchain_llm(safe_msg, summary)

    # Priority 1: Corrections (LLM or deterministic detector)
    is_corr, corr_field = detect_correction_intent(raw_msg, schema)
    if (decision and decision.intent == "correction") or is_corr:
        target_corr = (decision.correction_field if decision and decision.correction_field else corr_field)
        new_val = None
        if decision and target_corr and target_corr in decision.extracted_fields:
            new_val = decision.extracted_fields[target_corr]
        else:
            ext = extract_non_sensitive_entities(raw_msg, schema, target_corr)
            if target_corr and target_corr in ext:
                new_val = ext[target_corr]
        return {
            "application_id": app_id,
            "conversation_history": history,
            "current_intent": "correction",
            "reply_source": source_tag,
            "correction_request": {"field_key": target_corr, "new_value": new_val},
            "next_node": "handle_correction",
        }

    # Priority 1.5: Mid-flow service switch / pause / resume
    low_msg = raw_msg.lower()
    if (decision and decision.intent == "resume_application") or any(
        w in low_msg for w in ("resume ", "continue my previous", "go back to pension", "वापस आवेदन")
    ):
        return {
            "application_id": app_id,
            "preferred_language": pref_lang,
            "conversation_history": history,
            "current_intent": "resume_application",
            "reply_source": source_tag,
            "next_node": "save_and_resume_application",
        }

    is_switch = bool(decision and decision.intent == "switch_or_pause_service")
    if state.get("selected_service") and (
        is_switch
        or any(p in low_msg for p in ("before that", "complain about", "waterlogging", "other service", "another service", "इसके अलावा"))
    ):
        return {
            "application_id": app_id,
            "preferred_language": pref_lang,
            "conversation_history": history,
            "pending_discovery_problem": safe_msg,
            "current_intent": "switch_or_pause_service",
            "reply_source": source_tag,
            "next_node": "save_and_resume_application",
        }

    # Priority 1.8: Pending location collection for India-wide service discovery
    if state.get("pending_discovery_problem"):
        st_name, dist_name = extract_state_and_district(raw_msg)
        if decision and decision.user_state:
            st_name = decision.user_state
        if decision and decision.user_district:
            dist_name = decision.user_district
        return {
            "application_id": app_id,
            "preferred_language": pref_lang,
            "conversation_history": history,
            "user_state": st_name or state.get("user_state"),
            "user_district": dist_name or state.get("user_district"),
            "current_intent": "provide_location",
            "reply_source": source_tag,
            "next_node": "discover_unlisted_service",
        }

    # Priority 2: Informational Q&A (3-level fallback)
    if (decision and decision.intent == "question") or is_question_or_info_request(raw_msg):
        ans, qa_src = answer_user_question(raw_msg, state.get("selected_service"), sites, history)
        return {
            "application_id": app_id,
            "conversation_history": history,
            "current_intent": "question",
            "reply_source": qa_src,
            "assistant_message": ans,
            "next_node": "update_application_status",
        }

    # Priority 2.5: Pending spoken email confirmation ('Is oneeka@gmail.com correct?')
    if pending_type == "email_confirm" and state.get("pending_email_candidate"):
        candidate = state["pending_email_candidate"]
        low = raw_msg.lower()
        if any(w in low for w in ("yes", "yeah", "correct", "right", "ok", "okay", "हाँ", "सही", "ठीक")):
            collected = dict(state.get("collected_data", {}))
            collected["email"] = candidate
            return {
                "application_id": app_id,
                "preferred_language": pref_lang,
                "conversation_history": history,
                "collected_data": collected,
                "pending_email_candidate": None,
                "pending_input_type": "text",
                "current_intent": "email_confirmed",
                "assistant_message": _msg(
                    pref_lang,
                    f"Thank you. Your email address {candidate} has been updated. ",
                    f"धन्यवाद। आपका ईमेल पता {candidate} अपडेट कर दिया गया है। ",
                ),
                "next_node": "execute_form_action",
            }
        if any(w in low for w in ("no", "nope", "wrong", "incorrect", "नहीं", "गलत")):
            return {
                "application_id": app_id,
                "preferred_language": pref_lang,
                "conversation_history": history,
                "pending_email_candidate": None,
                "pending_field_key": "email",
                "pending_input_type": "text",
                "current_intent": "email_rejected",
                "assistant_message": _msg(
                    pref_lang,
                    "No problem. Please speak or type your email address again.",
                    "कोई बात नहीं। कृपया अपना ईमेल पता दोबारा बोलें या लिखें।",
                ),
                "next_node": "update_application_status",
            }
        # User may have spoken a corrected email directly
        retry_email = normalize_spoken_email(raw_msg, allow_bare_words=True)
        if retry_email and is_valid_email(retry_email):
            return {
                "application_id": app_id,
                "preferred_language": pref_lang,
                "conversation_history": history,
                "pending_email_candidate": retry_email,
                "pending_field_key": "email",
                "pending_input_type": "email_confirm",
                "assistant_message": _msg(
                    pref_lang,
                    f"I understood your email address as {retry_email}. Is that correct?",
                    f"मैंने आपका ईमेल पता {retry_email} समझा है। क्या यह सही है?",
                ),
                "next_node": "update_application_status",
            }

    # Priority 3: Pending checkbox decision
    if pending_type == "checkbox" and pending_fk:
        low = raw_msg.lower()
        accepted = decision.checkbox_accepted if (decision and decision.checkbox_accepted is not None) else (
            True if any(w in low for w in ("yes", "yeah", "confirm", "agree", "हाँ")) else
            False if any(w in low for w in ("no", "nope", "disagree", "नहीं")) else None
        )
        if accepted is not None:
            decisions = dict(state.get("checkbox_decisions", {}))
            decisions[pending_fk] = accepted
            return {
                "application_id": app_id,
                "conversation_history": history,
                "checkbox_decisions": decisions,
                "current_intent": "checkbox_decision",
                "reply_source": source_tag,
                "next_node": "handle_checkbox",
            }

    # Priority 4: Pending dropdown / radio decision
    if pending_type in ("dropdown", "radio") and pending_fk:
        opts = state.get("pending_options", [])
        chosen = decision.chosen_option if (decision and decision.chosen_option) else None
        if not chosen:
            for o in opts:
                if o.lower() in raw_msg.lower() or raw_msg.lower() in o.lower():
                    chosen = o
                    break
        if chosen:
            collected = dict(state.get("collected_data", {}))
            collected[pending_fk] = chosen
            return {
                "application_id": app_id,
                "conversation_history": history,
                "collected_data": collected,
                "current_intent": "dropdown_decision",
                "reply_source": source_tag,
                "next_node": "handle_dropdown",
            }

    # Priority 5: Service identification or India-wide discovery if no service selected yet
    if not state.get("selected_service"):
        svc = (decision.target_service if decision and decision.target_service in sites else None) or detect_service_from_text(raw_msg, sites)
        st_name, dist_name = extract_state_and_district(raw_msg)
        if decision and decision.user_state:
            st_name = decision.user_state
        if decision and decision.user_district:
            dist_name = decision.user_district
        if svc:
            supported_discovery = discover_indian_government_service.invoke(
                {
                    "problem_description": raw_msg,
                    "state": st_name,
                    "district_or_city": dist_name,
                }
            )
            if supported_discovery.get("location_required") and not st_name:
                return {
                    "application_id": app_id,
                    "preferred_language": pref_lang,
                    "original_request": state.get("original_request") or safe_msg,
                    "conversation_history": history,
                    "pending_discovery_problem": safe_msg,
                    "user_state": None,
                    "user_district": dist_name,
                    "current_intent": "service_discovery",
                    "reply_source": source_tag,
                    "next_node": "discover_unlisted_service",
                }
            return {
                "application_id": app_id,
                "preferred_language": pref_lang,
                "original_request": state.get("original_request") or safe_msg,
                "conversation_history": history,
                "selected_service": svc,
                "user_state": st_name or state.get("user_state"),
                "user_district": dist_name or state.get("user_district"),
                "current_intent": "identify_service",
                "reply_source": source_tag,
                "next_node": "identify_service",
            }
        return {
            "application_id": app_id,
            "preferred_language": pref_lang,
            "original_request": state.get("original_request") or safe_msg,
            "conversation_history": history,
            "pending_discovery_problem": safe_msg,
            "user_state": st_name or state.get("user_state"),
            "user_district": dist_name or state.get("user_district"),
            "current_intent": "service_discovery",
            "reply_source": source_tag,
            "next_node": "discover_unlisted_service",
        }

    # Priority 6: Spoken email normalization + confirmation before committing
    if pending_fk == "email":
        norm_email = normalize_spoken_email(raw_msg, allow_bare_words=True)
        if norm_email and is_valid_email(norm_email):
            return {
                "application_id": app_id,
                "preferred_language": pref_lang,
                "conversation_history": history,
                "pending_email_candidate": norm_email,
                "pending_field_key": "email",
                "pending_input_type": "email_confirm",
                "current_intent": "email_confirm",
                "reply_source": source_tag,
                "assistant_message": _msg(
                    pref_lang,
                    f"I understood your email address as {norm_email}. Is that correct?",
                    f"मैंने आपका ईमेल पता {norm_email} समझा है। क्या यह सही है?",
                ),
                "next_node": "update_application_status",
            }
        return {
            "application_id": app_id,
            "preferred_language": pref_lang,
            "conversation_history": history,
            "pending_field_key": "email",
            "pending_input_type": "text",
            "current_intent": "clarify_email",
            "assistant_message": _msg(
                pref_lang,
                "I could not interpret a valid email address. Please say it again (for example, name at gmail dot com) or type it manually.",
                "मैं सही ईमेल पता नहीं समझ पाया। कृपया दोबारा बोलें (जैसे name at gmail dot com) या नीचे टाइप करें।",
            ),
            "next_node": "update_application_status",
        }

    # Priority 7: Extract non-sensitive entities via structured LLM + deterministic fallback
    collected = dict(state.get("collected_data", {}))
    orig_resps = dict(state.get("original_user_responses", {}))
    if pending_fk:
        orig_resps[pending_fk] = safe_msg

    # Try structured LLM field extraction for the active pending field first
    if pending_fk:
        fmeta = next((f for f in schema if f["field_key"] == pending_fk), None)
        if (
            fmeta
            and not fmeta.get("sensitive")
            and not (
                is_location_statement(raw_msg)
                and pending_fk in ("first_name", "last_name", "full_name")
            )
        ):
            llm_ext = extract_field_with_llm(safe_msg, pending_fk, fmeta.get("label", pending_fk), history)
            if llm_ext:
                if llm_ext.needs_clarification or llm_ext.confidence == "low":
                    clar_q = llm_ext.clarification_question or _msg(
                        pref_lang,
                        f"Could you clarify your {fmeta.get('label', pending_fk)}?",
                        f"कृपया अपना {fmeta.get('label', pending_fk)} स्पष्ट करें?",
                    )
                    return {
                        "application_id": app_id,
                        "preferred_language": pref_lang,
                        "conversation_history": history,
                        "original_user_responses": orig_resps,
                        "assistant_message": clar_q,
                        "next_node": "update_application_status",
                    }
                if llm_ext.extracted_value:
                    collected[pending_fk] = llm_ext.extracted_value.strip()

    if decision and decision.extracted_fields:
        for k, v in decision.extracted_fields.items():
            if is_location_statement(raw_msg) and k in ("first_name", "last_name", "full_name"):
                continue
            if v and not any(f["field_key"] == k and f.get("sensitive") for f in schema):
                collected.setdefault(k, v.strip())

    regex_ext = extract_non_sensitive_entities(raw_msg, schema, pending_fk)
    for k, v in regex_ext.items():
        if k not in collected or k == pending_fk:
            collected[k] = v

    return {
        "application_id": app_id,
        "preferred_language": pref_lang,
        "conversation_history": history,
        "collected_data": collected,
        "original_user_responses": orig_resps,
        "current_intent": "provide_info",
        "reply_source": source_tag,
        "next_node": "execute_form_action",
    }


async def save_and_resume_application(state: VoxSevaAgentState) -> dict[str, Any]:
    """Pause an ongoing application without losing collected fields, or resume a paused one."""
    pref_lang = state.get("preferred_language") or state.get("language") or "English"
    paused = dict(state.get("paused_applications", {}))
    intent = state.get("current_intent")

    if intent == "resume_application":
        if not paused:
            return {
                "assistant_message": _msg(
                    pref_lang,
                    "There is no paused application to resume. How can I help you today?",
                    "कोई रुका हुआ आवेदन नहीं है। आज मैं आपकी क्या मदद कर सकता हूँ?",
                ),
                "next_node": "update_application_status",
            }
        last_id, saved = paused.popitem()
        return {
            "application_id": last_id,
            "selected_service": saved.get("selected_service"),
            "detected_schema": saved.get("detected_schema", []),
            "collected_data": saved.get("collected_data", {}),
            "checkbox_decisions": saved.get("checkbox_decisions", {}),
            "pending_field_key": saved.get("pending_field_key"),
            "pending_input_type": saved.get("pending_input_type", "text"),
            "application_state": saved.get("application_state", "Collecting Information"),
            "paused_applications": paused,
            "pending_discovery_problem": None,
            "assistant_message": _msg(
                pref_lang,
                f"Resuming your {saved.get('selected_service')} application ({last_id}). ",
                f"आपका {saved.get('selected_service')} आवेदन ({last_id}) फिर से शुरू कर रहे हैं। ",
            ),
            "next_node": "determine_next_action",
        }

    # Save current active application before switching
    cur_svc = state.get("selected_service")
    cur_id = state.get("application_id")
    if cur_svc and cur_id:
        paused[cur_id] = {
            "selected_service": cur_svc,
            "detected_schema": state.get("detected_schema", []),
            "collected_data": state.get("collected_data", {}),
            "checkbox_decisions": state.get("checkbox_decisions", {}),
            "pending_field_key": state.get("pending_field_key"),
            "pending_input_type": state.get("pending_input_type", "text"),
            "application_state": state.get("application_state", "Collecting Information"),
        }
    return {
        "paused_applications": paused,
        "selected_service": None,
        "detected_schema": [],
        "collected_data": {},
        "pending_field_key": None,
        "pending_input_type": "text",
        "next_node": "discover_unlisted_service",
    }


async def discover_unlisted_service(state: VoxSevaAgentState) -> dict[str, Any]:
    """Handle India-wide government service discovery, asking for state/location when needed."""
    pref_lang = state.get("preferred_language") or state.get("language") or "English"
    problem = state.get("pending_discovery_problem") or state.get("latest_user_message", "")
    user_state = state.get("user_state")
    user_district = state.get("user_district")

    discovery = discover_indian_government_service.invoke(
        {
            "problem_description": problem,
            "state": user_state,
            "district_or_city": user_district,
        }
    )

    supported_keys = set(load_sites().keys())
    direct_key = discovery.get("direct_portal_key") if discovery.get("direct_portal_key") in supported_keys else None
    helpline = f" Helpline: {discovery['official_helpline']}." if discovery.get("official_helpline") else ""
    paused_note = (
        _msg(
            pref_lang,
            " Your previous application is saved—say 'resume' anytime to continue it.",
            " आपका पिछला आवेदन सुरक्षित है—जारी रखने के लिए कभी भी 'resume' बोलें।",
        )
        if state.get("paused_applications")
        else ""
    )

    if direct_key and discovery.get("location_required", False) and not user_state:
        return {
            "application_state": "SERVICE_DISCOVERY",
            "pending_discovery_problem": problem,
            "pending_input_type": "text",
            "assistant_message": _msg(
                pref_lang,
                "I found a supported application form for this issue. Which state and district or city are you in?",
                "इस समस्या के लिए मुझे समर्थित आवेदन फ़ॉर्म मिला है। आप किस राज्य और जिले या शहर में हैं?",
            ),
            "next_node": "update_application_status",
        }

    if direct_key:
        return {
            "selected_service": direct_key,
            "pending_discovery_problem": None,
            "service_discovery_result": discovery,
            "application_state": "Collecting Information",
            "next_node": "inspect_website",
        }

    link_only_note = _msg(
        pref_lang,
        "This issue is not available as a supported form in VoxSeva. The relevant official website is:",
        "यह समस्या VoxSeva के समर्थित फ़ॉर्म में उपलब्ध नहीं है। संबंधित आधिकारिक वेबसाइट:",
    )
    msg = _msg(
        pref_lang,
        (
            f"{link_only_note} **{discovery['official_portal_name']}**: {discovery['verified_official_url']}. "
            f"For '{problem}' in {user_state}"
            f"{f' ({user_district})' if user_district else ''}, this is handled by **{discovery['responsible_department']}** "
            f"({discovery['government_level']} level)."
            f"{helpline} {discovery['guidance']}{paused_note}"
        ),
        (
            f"{link_only_note} **{discovery['official_portal_name']}**: {discovery['verified_official_url']}। "
            f"{user_state} में '{problem}' के लिए संबंधित विभाग **{discovery['responsible_department']}** ({discovery['government_level']}) है। "
            f"{helpline} {paused_note}"
        ),
    )
    return {
        "pending_discovery_problem": None,
        "service_discovery_result": discovery,
        "assistant_message": msg,
        "reply_source": discovery.get("verification_status", "India Service Directory"),
        "next_node": "update_application_status",
    }


async def identify_service(state: VoxSevaAgentState) -> dict[str, Any]:
    svc = state.get("selected_service")
    if not svc:
        return {
            "application_state": "Started",
            "assistant_message": "Sure, I can help. Which service do you need—for example, Old Age Pension or Civic Grievance?",
            "next_node": "update_application_status",
        }
    return {"application_state": "Collecting Information", "next_node": "inspect_website"}


async def inspect_website_node(state: VoxSevaAgentState) -> dict[str, Any]:
    svc = state.get("selected_service") or ""
    res = await playwright_manager.inspect_site(svc, re_inspect=False, session_id=state.get("session_id", ""))
    if res.get("security_blocked"):
        return {
            "security_blocked": True,
            "security_reason": res.get("security_reason"),
            "latest_screenshot": res.get("latest_screenshot"),
            "used_fallback": bool(res.get("used_fallback", False)),
            "pending_input_type": "blocked",
            "assistant_message": res.get("security_reason", "Portal requires manual completion."),
            "next_node": "update_application_status",
        }
    if res.get("status") == "error" or not res.get("fields"):
        return {
            "selected_service": None,
            "application_state": "Started",
            "error_info": res.get("error", "Could not inspect portal fields."),
            "assistant_message": f"Could not inspect the portal right now ({res.get('error', 'no fields found')}). Please try again.",
            "next_node": "update_application_status",
        }

    fields = res.get("fields", [])
    # Extract any entities already present in the initial request
    collected = dict(state.get("collected_data", {}))
    collected.update(extract_non_sensitive_entities(state.get("latest_user_message", ""), fields, None))

    return {
        "website_url": res.get("url_loaded", ""),
        "website_inspection": res,
        "detected_schema": fields,
        "collected_data": collected,
        "latest_screenshot": res.get("latest_screenshot"),
        "used_fallback": bool(res.get("used_fallback", False)),
        "next_node": "analyse_form",
    }


async def analyse_form(state: VoxSevaAgentState) -> dict[str, Any]:
    schema = state.get("detected_schema", [])
    analysis = analyse_form_requirements.invoke({"detected_schema": schema})
    return {
        "sensitive_fields": analysis.get("sensitive_fields", []),
        "next_node": "execute_form_action" if state.get("collected_data") else "determine_next_action",
    }


async def handle_correction(state: VoxSevaAgentState) -> dict[str, Any]:
    corr = state.get("correction_request") or {}
    fk = corr.get("field_key")
    new_val = corr.get("new_value")
    schema = state.get("detected_schema", [])

    if not fk:
        msg = clarify_user_response.invoke(
            {"ambiguous_text": state.get("latest_user_message", ""), "candidate_fields": [f["field_key"] for f in schema]}
        )
        return {"assistant_message": msg, "next_node": "update_application_status"}

    fmeta = next((f for f in schema if f["field_key"] == fk), None)
    if fmeta and fmeta.get("sensitive"):
        return {
            "pending_field_key": fk,
            "pending_input_type": "sensitive",
            "application_state": "Awaiting User Input",
            "user_verbal_confirmed": False,
            "assistant_message": f"No problem. Please enter your updated {fmeta['label']} manually in the secure field below.",
            "next_node": "update_application_status",
        }

    if new_val:
        res = handle_user_correction.invoke(
            {"collected_data": state.get("collected_data", {}), "field_key": fk, "new_value": new_val}
        )
        return {
            "collected_data": res["collected_data"],
            "corrected_data": {fk: new_val},
            "user_verbal_confirmed": False,
            "assistant_message": f"No problem. I have updated your {fk.replace('_', ' ')} to {new_val}. ",
            "next_node": "execute_form_action",
        }

    return {
        "pending_field_key": fk,
        "pending_input_type": "text",
        "user_verbal_confirmed": False,
        "assistant_message": f"Sure, what should I update your {fk.replace('_', ' ')} to?",
        "next_node": "update_application_status",
    }


async def handle_checkbox(state: VoxSevaAgentState) -> dict[str, Any]:
    fk = state.get("pending_field_key")
    session_id = state.get("session_id", "")
    decisions = state.get("checkbox_decisions", {})
    schema = state.get("detected_schema", [])
    fmeta = next((f for f in schema if f["field_key"] == fk), None)
    svc = state.get("selected_service") or ""

    if fmeta and fk in decisions:
        res = await playwright_manager.interact_fields(
            svc,
            [
                {
                    "field_key": fk,
                    "selector": fmeta.get("selector", ""),
                    "input_type": "checkbox",
                    "value": "true" if decisions[fk] else "false",
                    "frame_index": int(fmeta.get("frame_index", 0)),
                }
            ],
            session_id=session_id,
        )
        updates = await rescan_form_state(state)
        updates["latest_screenshot"] = (
            res.get("latest_screenshot")
            or updates.get("latest_screenshot")
            or state.get("latest_screenshot")
        )
        return updates
    return {"next_node": "determine_next_action"}


async def handle_dropdown(state: VoxSevaAgentState) -> dict[str, Any]:
    return {"next_node": "execute_form_action"}


async def execute_form_action(state: VoxSevaAgentState) -> dict[str, Any]:
    svc = state.get("selected_service")
    schema = state.get("detected_schema", [])
    collected = state.get("collected_data", {})
    session_id = state.get("session_id", "")

    if not svc or not schema:
        return {"next_node": "determine_next_action"}

    actions: list[dict[str, Any]] = []
    for f in schema:
        fk = f["field_key"]
        itype = f.get("input_type", "text")
        if itype in ("file", "checkbox"):
            continue
        val = get_sensitive_value(session_id, fk) if f.get("sensitive") else collected.get(fk)
        if val:
            actions.append(
                {
                    "field_key": fk,
                    "selector": f.get("selector", ""),
                    "input_type": itype,
                    "value": str(val),
                    "frame_index": int(f.get("frame_index", 0)),
                }
            )

    if actions:
        res = await playwright_manager.interact_fields(svc, actions, session_id=session_id)
        refreshed = await rescan_form_state(state)
        refreshed.update(
            {
                "latest_screenshot": res.get("latest_screenshot") or refreshed.get("latest_screenshot"),
                "used_fallback": bool(res.get("used_fallback", state.get("used_fallback", False))),
                "tool_results": res.get("results", []),
            }
        )
        return refreshed
    return {"next_node": "determine_next_action"}


async def rescan_form_state(state: VoxSevaAgentState) -> dict[str, Any]:
    """Re-inspect the active portal after an answer to find newly revealed form fields."""
    svc = state.get("selected_service") or ""
    if not svc:
        return {"next_node": "determine_next_action"}

    session_id = state.get("session_id", "")
    result = await playwright_manager.inspect_site(svc, re_inspect=True, session_id=session_id)
    if result.get("security_blocked"):
        return {
            "security_blocked": True,
            "security_reason": result.get("security_reason"),
            "latest_screenshot": result.get("latest_screenshot") or state.get("latest_screenshot"),
            "pending_input_type": "blocked",
            "assistant_message": result.get("security_reason", "Portal requires manual completion."),
            "next_node": "update_application_status",
        }
    if result.get("status") == "error" or not result.get("fields"):
        return {
            "error_info": result.get("error", "Could not rescan portal fields."),
            "verified_field_values": {},
            "assistant_message": (
                f"Your response was recorded, but I could not rescan the form "
                f"({result.get('error', 'no fields found')}). Please try again."
            ),
            "next_node": "update_application_status",
        }

    schema = result["fields"]
    valid_keys = {field["field_key"] for field in schema}
    collected = state.get("collected_data", {})
    filtered_collected = {key: value for key, value in collected.items() if key in valid_keys}
    verified = await playwright_manager.verify_field_values(schema, session_id=session_id)
    sensitive_provided = get_sensitive_keys(session_id)
    progress_state = {
        **state,
        "detected_schema": schema,
        "collected_data": filtered_collected,
        "verified_field_values": verified,
        "sensitive_fields_provided": sensitive_provided,
    }
    return {
        "detected_schema": schema,
        "collected_data": filtered_collected,
        "verified_field_values": verified,
        "sensitive_fields_provided": sensitive_provided,
        "field_statuses": _build_form_progress(progress_state)["fields"],
        "error_info": None,
        "website_inspection": result,
        "latest_screenshot": result.get("latest_screenshot") or state.get("latest_screenshot"),
        "used_fallback": bool(result.get("used_fallback", state.get("used_fallback", False))),
        "next_node": "determine_next_action",
    }


async def determine_next_action(state: VoxSevaAgentState) -> dict[str, Any]:
    """Inspect remaining missing/invalid fields and decide the next question or review."""
    iters = int(state.get("iteration_count", 0)) + 1
    session_id = state.get("session_id", "")
    schema = state.get("detected_schema", [])
    collected = state.get("collected_data", {})
    decisions = state.get("checkbox_decisions", {})
    if iters > MAX_AGENT_ITERATIONS:
        completion = check_form_completion.invoke(
            {
                "session_id": session_id,
                "detected_schema": schema,
                "collected_data": collected,
                "checkbox_decisions": decisions,
                "verified_field_values": state.get("verified_field_values", {}),
            }
        )
        return {
            "iteration_count": iters,
            "application_state": "PAUSED",
            "missing_fields": completion.get("missing_fields", []),
            "assistant_message": "I saved the information collected so far. The remaining required fields are incomplete, so I have paused this application; you can continue later.",
            "next_node": "update_application_status",
        }

    sens_provided = get_sensitive_keys(session_id)

    completion = check_form_completion.invoke(
        {
            "session_id": session_id,
            "detected_schema": schema,
            "collected_data": collected,
            "checkbox_decisions": decisions,
            "verified_field_values": state.get("verified_field_values", {}),
        }
    )
    missing = completion.get("missing_fields", [])
    invalid = completion.get("invalid_fields", {})
    prefix = state.get("assistant_message", "") if state.get("current_intent") == "correction" else ""

    if invalid:
        bad_fk, err_txt = next(iter(invalid.items()))
        bad_field = next((f for f in schema if f["field_key"] == bad_fk), {})
        if bad_field.get("sensitive") and "could not be verified" in err_txt.lower():
            return {
                "iteration_count": iters,
                "sensitive_fields_provided": sens_provided,
                "missing_fields": missing,
                "pending_field_key": None,
                "pending_input_type": "text",
                "application_state": "Collecting Information",
                "error_info": err_txt,
                "assistant_message": (
                    f"I received your {bad_field.get('label', bad_fk)} securely, but could not verify "
                    "that the demo form accepted it. You do not need to send it again. Say “retry” "
                    "and I will try filling the form again."
                ),
                "next_node": "update_application_status",
            }
        return {
            "iteration_count": iters,
            "sensitive_fields_provided": sens_provided,
            "missing_fields": missing,
            "pending_field_key": bad_fk,
            "pending_input_type": "sensitive" if any(f["field_key"] == bad_fk and f.get("sensitive") for f in schema) else "text",
            "assistant_message": f"{prefix}{err_txt} Please provide a valid {bad_fk.replace('_', ' ')}.",
            "next_node": "update_application_status",
        }

    if not missing:
        return {
            "iteration_count": iters,
            "sensitive_fields_provided": sens_provided,
            "missing_fields": [],
            "pending_field_key": None,
            "next_node": "prepare_review",
        }

    next_fk = missing[0]
    fmeta = next((f for f in schema if f["field_key"] == next_fk), None)
    if not fmeta:
        return {"iteration_count": iters, "next_node": "prepare_review"}

    q_hist = list(state.get("question_history", []))
    prev_fk = state.get("pending_field_key")
    if prev_fk and prev_fk != next_fk and prev_fk not in q_hist:
        q_hist.append(prev_fk)

    itype = fmeta.get("input_type", "text")
    if itype == "checkbox":
        cb_list = inspect_checkbox_options.invoke({"detected_schema": schema})
        cb_info = next((c for c in cb_list if c["field_key"] == next_fk), {"field_key": next_fk, "label": fmeta["label"]})
        q_txt = request_checkbox_confirmation.invoke(
            {"field_label": fmeta["label"], "required": bool(fmeta.get("required"))}
        )
        return {
            "iteration_count": iters,
            "sensitive_fields_provided": sens_provided,
            "missing_fields": missing,
            "question_history": q_hist,
            "pending_field_key": next_fk,
            "pending_input_type": "checkbox",
            "pending_checkbox": cb_info,
            "pending_options": [],
            "application_state": "Awaiting User Input",
            "assistant_message": f"{prefix}{q_txt}",
            "next_node": "update_application_status",
        }

    if itype in ("select", "radio"):
        dd = inspect_dropdown_options.invoke({"detected_schema": schema, "field_key": next_fk})
        opts = dd.get("options", [])
        q_txt = ask_user.invoke(
            {"field_label": fmeta["label"], "field_key": next_fk, "sensitive": False, "options": opts}
        )
        return {
            "iteration_count": iters,
            "sensitive_fields_provided": sens_provided,
            "missing_fields": missing,
            "question_history": q_hist,
            "pending_field_key": next_fk,
            "pending_input_type": "dropdown" if itype == "select" else "radio",
            "pending_options": opts,
            "pending_checkbox": None,
            "application_state": "Collecting Information",
            "assistant_message": f"{prefix}{q_txt}",
            "next_node": "update_application_status",
        }

    if fmeta.get("sensitive"):
        why = SENSITIVE_WHY_EXPLANATIONS.get(next_fk, f"Your {fmeta['label']} is required.")
        q_txt = ask_user.invoke(
            {"field_label": fmeta["label"], "field_key": next_fk, "sensitive": True}
        )
        return {
            "iteration_count": iters,
            "sensitive_fields_provided": sens_provided,
            "missing_fields": missing,
            "question_history": q_hist,
            "pending_field_key": next_fk,
            "pending_input_type": "sensitive",
            "pending_options": [],
            "pending_checkbox": None,
            "application_state": "Awaiting User Input",
            "assistant_message": f"{prefix}{why} {q_txt}",
            "next_node": "update_application_status",
        }

    q_txt = ask_user.invoke(
        {"field_label": fmeta["label"], "field_key": next_fk, "sensitive": False}
    )
    return {
        "iteration_count": iters,
        "sensitive_fields_provided": sens_provided,
        "missing_fields": missing,
        "question_history": q_hist,
        "pending_field_key": next_fk,
        "pending_input_type": "text",
        "pending_options": [],
        "pending_checkbox": None,
        "application_state": "Collecting Information",
        "assistant_message": f"{prefix}{q_txt}",
        "next_node": "update_application_status",
    }


async def prepare_review(state: VoxSevaAgentState) -> dict[str, Any]:
    pref_lang = state.get("preferred_language") or state.get("language") or "English"
    session_id = state.get("session_id", "")
    svc = state.get("selected_service") or ""
    schema = state.get("detected_schema", [])
    if svc:
        re_res = await playwright_manager.inspect_site(svc, re_inspect=True, session_id=session_id)
        if re_res.get("fields"):
            schema = re_res["fields"]
        verified = await playwright_manager.verify_field_values(schema, session_id=session_id)
    else:
        verified = state.get("verified_field_values", {})
    completion = check_form_completion.invoke(
        {
            "session_id": session_id,
            "detected_schema": schema,
            "collected_data": state.get("collected_data", {}),
            "checkbox_decisions": state.get("checkbox_decisions", {}),
            "verified_field_values": verified,
        }
    )
    if not completion.get("complete"):
        missing = completion.get("missing_fields", [])
        invalid = completion.get("invalid_fields", {})
        detail = ", ".join(missing) or ", ".join(invalid.keys()) or "required information"
        msg = _msg(
            pref_lang,
            f"Review cannot be opened yet. The website still requires: {detail}.",
            f"अभी समीक्षा नहीं खोली जा सकती। वेबसाइट पर ये विवरण अभी बाकी हैं: {detail}।",
        )
        return {
            "detected_schema": schema,
            "verified_field_values": verified,
            "missing_fields": missing,
            "application_state": "Collecting Information",
            "pending_input_type": "text",
            "assistant_message": msg,
            "next_node": "determine_next_action",
        }
    summary = prepare_application_review.invoke(
        {
            "session_id": state.get("session_id", ""),
            "detected_schema": state.get("detected_schema", []),
            "collected_data": state.get("collected_data", {}),
            "checkbox_decisions": state.get("checkbox_decisions", {}),
        }
    )
    return {
        "review_summary": summary,
        "application_state": "Ready for Review",
        "pending_input_type": "review",
        "assistant_message": _msg(
            pref_lang,
            "All required fields are filled and ready for your review. Please check the summary, say or type 'Yes, submit', and click 'Confirm and Submit'.",
            "सभी आवश्यक विवरण भर दिए गए हैं और समीक्षा के लिए तैयार हैं। कृपया विवरण जांचें, 'हाँ, जमा करें' बोलें या लिखें, और 'Confirm and Submit' पर क्लिक करें।",
        ),
        "next_node": "await_user_confirmation",
    }


async def await_user_confirmation(state: VoxSevaAgentState) -> dict[str, Any]:
    return {"next_node": "update_application_status"}


async def update_application_status(state: VoxSevaAgentState) -> dict[str, Any]:
    history = list(state.get("conversation_history", []))
    pref_lang = state.get("preferred_language") or state.get("language") or "English"
    draft = redact_sensitive_from_text(state.get("assistant_message", ""))
    msg = (
        generate_assistant_response_with_llm(
            response_draft=draft,
            language=pref_lang,
            context={
                "selected_service": state.get("selected_service"),
                "application_state": state.get("application_state"),
                "pending_field_key": state.get("pending_field_key"),
                "pending_input_type": state.get("pending_input_type"),
                "pending_options": state.get("pending_options", []),
                "form_progress": _build_form_progress(state),
                "missing_fields": state.get("missing_fields", []),
                "error_info": state.get("error_info"),
                "reference_number": state.get("reference_number"),
            },
        )
        if draft
        else ""
    )
    speech_ready = format_speech_text(msg, pref_lang) if msg else ""
    if msg:
        history.append({"role": "assistant", "text": redact_sensitive_from_text(msg)})
    return {
        "assistant_message": msg,
        "reply_source": f"Gemini ({LLM_MODEL})" if msg else state.get("reply_source", ""),
        "conversation_history": history,
        "speech_text": speech_ready,
        "preferred_language": pref_lang,
        "language": pref_lang,
        "iteration_count": 0,
    }


def _route_next(state: VoxSevaAgentState) -> str:
    return state.get("next_node") or "update_application_status"


def build_voxseva_graph():
    builder = StateGraph(VoxSevaAgentState)
    builder.add_node("understand_user_request", understand_user_request)
    builder.add_node("save_and_resume_application", save_and_resume_application)
    builder.add_node("discover_unlisted_service", discover_unlisted_service)
    builder.add_node("identify_service", identify_service)
    builder.add_node("inspect_website", inspect_website_node)
    builder.add_node("analyse_form", analyse_form)
    builder.add_node("handle_correction", handle_correction)
    builder.add_node("handle_checkbox", handle_checkbox)
    builder.add_node("handle_dropdown", handle_dropdown)
    builder.add_node("execute_form_action", execute_form_action)
    builder.add_node("determine_next_action", determine_next_action)
    builder.add_node("prepare_review", prepare_review)
    builder.add_node("await_user_confirmation", await_user_confirmation)
    builder.add_node("update_application_status", update_application_status)

    builder.add_edge(START, "understand_user_request")
    builder.add_conditional_edges("understand_user_request", _route_next)
    builder.add_conditional_edges("save_and_resume_application", _route_next)
    builder.add_conditional_edges("discover_unlisted_service", _route_next)
    builder.add_conditional_edges("identify_service", _route_next)
    builder.add_conditional_edges("inspect_website", _route_next)
    builder.add_conditional_edges("analyse_form", _route_next)
    builder.add_conditional_edges("handle_correction", _route_next)
    builder.add_conditional_edges("handle_checkbox", _route_next)
    builder.add_conditional_edges("handle_dropdown", _route_next)
    builder.add_conditional_edges("execute_form_action", _route_next)
    builder.add_conditional_edges("determine_next_action", _route_next)
    builder.add_conditional_edges("prepare_review", _route_next)
    builder.add_conditional_edges("await_user_confirmation", _route_next)
    builder.add_edge("update_application_status", END)

    return builder.compile(checkpointer=_checkpointer)


voxseva_graph = build_voxseva_graph()
