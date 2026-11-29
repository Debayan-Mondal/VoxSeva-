import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
LLM_MODEL = (os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-2.0-flash").strip()


class AgentDecision(BaseModel):
    """Structured decision returned by the LangChain LLM central brain."""

    intent: str = Field(
        description="One of: correction, go_back, confirm_submit, question, select_service, provide_info, checkbox_decision, dropdown_decision, clarify"
    )
    target_service: str | None = Field(default=None, description="Portal key from sites.json if identified")
    correction_field: str | None = Field(default=None, description="Target field_key if intent is correction")
    extracted_fields: dict[str, str] = Field(
        default_factory=dict,
        description="Non-sensitive field_key -> value pairs extracted from the user message",
    )
    chosen_option: str | None = Field(default=None, description="Selected dropdown or radio option if applicable")
    checkbox_accepted: bool | None = Field(default=None, description="True/False if user answered a checkbox confirmation")
    clarification_question: str | None = Field(default=None, description="Clarifying question if user intent is ambiguous")


def get_chat_model(temperature: float = 0.0):
    """Return a LangChain ChatGoogleGenerativeAI model if GEMINI_API_KEY is configured, else None."""
    if not GEMINI_API_KEY:
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=temperature,
            timeout=15,
            max_retries=2,
        )
    except Exception:
        return None


def reason_with_langchain_llm(
    user_message: str,
    state_summary: dict[str, Any],
) -> tuple[AgentDecision | None, str]:
    """
    Use LangChain ChatGoogleGenerativeAI with structured output as the central reasoning engine.
    Returns (AgentDecision | None, source_tag). Never receives sensitive values.
    """
    llm = get_chat_model(temperature=0.0)
    if llm is None:
        return None, "Deterministic Local Agent"

    system_prompt = (
        "You are the central reasoning brain of VoxSeva, a multilingual voice-first citizen-service agent.\n"
        "Analyze the user's message against the current LangGraph application state and decide the exact intent.\n\n"
        "STRICT PRIORITY ORDER:\n"
        "1. 'correction': If the user wants to change, fix, or update ANY previously given field (e.g. 'change my age', 'wrong district', 'my age is actually 65').\n"
        "2. 'go_back': If the user asks to go back to the previous question.\n"
        "3. 'confirm_submit': If the user explicitly confirms submission (e.g. 'Yes, submit').\n"
        "4. 'question': If the user asks a question about eligibility, documents, fees, or procedures.\n"
        "5. 'checkbox_decision' / 'dropdown_decision': If a checkbox or dropdown is currently pending and the user answers it.\n"
        "6. 'select_service' / 'provide_info': If the user names a service or provides non-sensitive field values.\n\n"
        "PRIVACY & SAFETY RULES:\n"
        "- NEVER extract or store sensitive values (Aadhaar, PAN, mobile/phone, bank account, IFSC, OTP, password).\n"
        "- NEVER invent values not stated by the user.\n"
        "- NEVER invent dropdown options; match against pending_options if provided.\n"
    )
    human_prompt = (
        f"Current State Summary (JSON):\n{json.dumps(state_summary, ensure_ascii=False)}\n\n"
        f"User Message:\n{json.dumps(user_message, ensure_ascii=False)}"
    )

    try:
        structured_llm = llm.with_structured_output(AgentDecision)
        decision = structured_llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
        if isinstance(decision, AgentDecision):
            return decision, f"LangChain Gemini ({LLM_MODEL})"
    except Exception:
        # Fallback to plain text JSON parsing if structured output is unsupported on a model variant
        try:
            resp = llm.invoke([SystemMessage(content=system_prompt + "\nReturn ONLY valid JSON matching AgentDecision."), HumanMessage(content=human_prompt)])
            raw = str(resp.content or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
            data = json.loads(raw)
            return AgentDecision(**data), f"LangChain Gemini ({LLM_MODEL})"
        except Exception:
            pass

    return None, "Deterministic Local Agent (Gemini Fallback)"


def generate_grounded_qa_with_langchain(
    question: str,
    service_name: str,
    official_url: str,
    retrieved_snippets: list[str],
    recent_history: list[dict[str, str]],
) -> tuple[str | None, str]:
    """Use LangChain LLM to synthesize a grounded answer from official snippets or general guidance."""
    llm = get_chat_model(temperature=0.2)
    if llm is None:
        return None, "Local/Website Fallback (GEMINI_API_KEY not set)"

    sys_msg = SystemMessage(
        content=(
            "You are VoxSeva's citizen-service assistant.\n"
            "Rules:\n"
            "- Ground answers in the provided official snippets when available.\n"
            "- Clearly distinguish verified facts from general AI explanations.\n"
            "- NEVER invent government schemes, fees, deadlines, or official rules.\n"
            "- If unsure, advise verifying on the official portal."
        )
    )
    hum_msg = HumanMessage(
        content=json.dumps(
            {
                "service": service_name,
                "official_url": official_url,
                "retrieved_snippets": retrieved_snippets,
                "recent_history": recent_history[-4:],
                "question": question,
            },
            ensure_ascii=False,
        )
    )
    try:
        resp = llm.invoke([sys_msg, hum_msg])
        text = str(resp.content or "").strip()
        if text:
            return text, f"LangChain Gemini ({LLM_MODEL})"
    except Exception:
        pass
    return None, "Official Portal Recommended (Gemini Unavailable)"
