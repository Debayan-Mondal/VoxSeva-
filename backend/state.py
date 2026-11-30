from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

# Isolated in-memory vault for sensitive values (NEVER stored in LangGraph checkpoints,
# conversation history, ordinary logs, or LLM prompts).
_SENSITIVE_VAULT: dict[str, dict[str, str]] = {}


def set_sensitive_value(session_id: str, field_key: str, value: str) -> None:
    _SENSITIVE_VAULT.setdefault(session_id, {})[field_key] = value


def get_sensitive_value(session_id: str, field_key: str) -> str:
    return _SENSITIVE_VAULT.get(session_id, {}).get(field_key, "")


def get_sensitive_keys(session_id: str) -> list[str]:
    return [k for k, v in _SENSITIVE_VAULT.get(session_id, {}).items() if v]


def clear_sensitive_vault(session_id: str) -> None:
    _SENSITIVE_VAULT.pop(session_id, None)


class FormFieldSchema(BaseModel):
    field_key: str
    label: str
    name: str = ""
    id: str = ""
    tag: str = "input"
    input_type: str = "text"
    placeholder: str = ""
    required: bool = False
    options: list[str] = Field(default_factory=list)
    validation: dict[str, Any] = Field(default_factory=dict)
    selector: str = ""
    frame_index: int = 0
    sensitive: bool = False
    purpose: str = ""


class AgentTurnRequest(BaseModel):
    session_id: str
    message: str
    language: str = "English"
    document_consent: bool = False


class SensitiveSubmitRequest(BaseModel):
    session_id: str
    field_key: str
    value: str


class CheckboxDecisionRequest(BaseModel):
    session_id: str
    field_key: str
    accepted: bool


class DropdownSelectRequest(BaseModel):
    session_id: str
    field_key: str
    option: str


class AgentSubmitRequest(BaseModel):
    session_id: str
    physical_confirm: bool = False


class AgentTurnResponse(BaseModel):
    session_id: str
    application_id: str
    assistant_message: str
    speech_text: str = ""
    preferred_language: str = "English"
    reply_source: str = ""
    application_state: str
    selected_service: str | None = None
    pending_field_key: str | None = None
    pending_input_type: Literal["text", "sensitive", "checkbox", "dropdown", "radio", "email_confirm", "review", "submitted", "blocked"] = "text"
    pending_options: list[str] = Field(default_factory=list)
    pending_checkbox: dict[str, Any] | None = None
    pending_email_candidate: str | None = None
    collected_data: dict[str, str] = Field(default_factory=dict)
    sensitive_fields_provided: list[str] = Field(default_factory=list)
    detected_schema: list[dict[str, Any]] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    review_summary: list[dict[str, str]] = Field(default_factory=list)
    user_verbal_confirmed: bool = False
    submission_status: str = "Not Started"
    reference_number: str | None = None
    latest_screenshot: str | None = None
    used_fallback: bool = False
    security_blocked: bool = False
    security_reason: str | None = None
    error_info: str | None = None
    user_state: str | None = None
    user_district: str | None = None
    service_discovery_result: dict[str, Any] | None = None
    paused_applications_summary: list[dict[str, str]] = Field(default_factory=list)


class VoxSevaAgentState(TypedDict, total=False):
    session_id: str
    application_id: str
    original_request: str
    latest_user_message: str
    language: str
    selected_service: str | None
    conversation_history: list[dict[str, str]]
    current_intent: str
    application_state: str
    website_url: str
    website_inspection: dict[str, Any]
    detected_schema: list[dict[str, Any]]
    collected_data: dict[str, str]
    corrected_data: dict[str, str]
    missing_fields: list[str]
    sensitive_fields: list[str]
    sensitive_fields_provided: list[str]
    checkbox_decisions: dict[str, bool]
    validation_results: dict[str, Any]
    pending_question: str
    pending_field_key: str | None
    pending_input_type: str
    pending_options: list[str]
    pending_checkbox: dict[str, Any] | None
    question_history: list[str]
    correction_request: dict[str, Any] | None
    tool_results: list[dict[str, Any]]
    review_summary: list[dict[str, str]]
    user_verbal_confirmed: bool
    submission_status: str
    reference_number: str | None
    error_info: str | None
    latest_screenshot: str | None
    used_fallback: bool
    security_blocked: bool
    security_reason: str | None
    document_consent: bool
    assistant_message: str
    speech_text: str
    preferred_language: str
    pending_email_candidate: str | None
    field_retry_counts: dict[str, int]
    last_schema_signature: str
    unchanged_loop_count: int
    verified_field_values: dict[str, str]
    field_statuses: dict[str, dict[str, Any]]
    user_state: str | None
    user_district: str | None
    pending_discovery_problem: str | None
    service_discovery_result: dict[str, Any] | None
    paused_applications: dict[str, dict[str, Any]]
    original_user_responses: dict[str, str]
    reply_source: str
    next_node: str
    iteration_count: int
