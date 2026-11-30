import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from assistant import strip_markdown_for_speech

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
LLM_MODEL = (os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-2.0-flash").strip()

SPEECH_FORMATTER_SYSTEM_PROMPT = (
    "You are VoxSeva's speech response formatter.\n"
    "Your task is to convert the provided assistant response into clean, natural, human-readable plain text suitable for text-to-speech.\n"
    "Strict requirements:\n"
    "- Output only plain text.\n"
    "- Do not use Markdown.\n"
    "- Do not use headings, bullet points, numbered lists, tables, or code blocks.\n"
    "- Do not include HTML, XML, JSON, or programming syntax.\n"
    "- Do not include asterisks, hash symbols, backticks, or unnecessary formatting characters.\n"
    "- Remove unnecessary special symbols that cannot be naturally spoken.\n"
    "- Preserve the original meaning and important information.\n"
    "- Do not invent additional facts or instructions.\n"
    "- Do not change the user's provided information.\n"
    "- Maintain the language of the original assistant response.\n"
    "- If the response is in Hindi, produce natural Hindi in Devanagari script.\n"
    "- If the response is in English, produce natural English.\n"
    "- Preserve email addresses, URLs, dates, numbers, and other structured information accurately.\n"
    "- Convert symbols into natural spoken representations only when necessary for speech.\n"
    "- Keep responses concise and easy to understand.\n"
    "- Do not add introductory phrases such as 'Here is your response'.\n"
    "- Do not return explanations about the formatting process.\n"
    "- Return only the final speech-ready plain text."
)


class AgentDecision(BaseModel):
    """Structured decision returned by the LangChain LLM central brain."""

    intent: str = Field(
        description=(
            "One of: correction, switch_or_pause_service, resume_application, go_back, confirm_submit, "
            "question, service_discovery, provide_location, select_service, provide_info, "
            "checkbox_decision, dropdown_decision, clarify"
        )
    )
    target_service: str | None = Field(default=None, description="Portal key from sites.json if identified")
    correction_field: str | None = Field(default=None, description="Target field_key if intent is correction")
    extracted_fields: dict[str, str] = Field(
        default_factory=dict,
        description="Clean normalized non-sensitive field_key -> value pairs (NEVER full sentences)",
    )
    user_state: str | None = Field(default=None, description="Indian state/UT if mentioned")
    user_district: str | None = Field(default=None, description="District, city, or municipality if mentioned")
    chosen_option: str | None = Field(default=None, description="Selected dropdown or radio option if applicable")
    checkbox_accepted: bool | None = Field(default=None, description="True/False if user answered a checkbox confirmation")
    clarification_question: str | None = Field(default=None, description="Clarifying question if user intent is ambiguous")


class FieldExtractionResult(BaseModel):
    """Structured extraction for a single form field from natural conversational speech."""

    field_name: str
    extracted_value: str | None = Field(default=None, description="Clean value only, without filler words like 'my name is'")
    confidence: str = Field(default="high", description="high, medium, or low")
    needs_clarification: bool = Field(default=False)
    clarification_question: str | None = Field(default=None)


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
        "You are the central reasoning brain of VoxSeva, a multilingual voice-first Indian citizen-service agent.\n"
        "You natively understand English, Hindi (Devanagari), and Hinglish (Romanized Hindi).\n"
        "Analyze the user's message against the current LangGraph application state and decide the exact intent.\n\n"
        "STRICT PRIORITY ORDER:\n"
        "1. 'correction': User wants to change, fix, or update ANY previously given field "
        "(e.g. 'change my age', 'update my email', 'मेरा ईमेल अपडेट कर दो', 'actually my last name is Kundu'). "
        "IMPORTANT: If the user says 'update my email', set intent='correction' and correction_field='email', "
        "and DO NOT put 'update my email' into extracted_fields.\n"
        "2. 'switch_or_pause_service': User interrupts to ask about or switch to a different service/problem "
        "(e.g. 'Actually, before that, I want to complain about waterlogging in my area').\n"
        "3. 'resume_application': User wants to resume a paused application.\n"
        "4. 'go_back': User asks to go back to the previous question.\n"
        "5. 'confirm_submit': User explicitly confirms submission (e.g. 'Yes, submit', 'हाँ, जमा करें').\n"
        "6. 'question': User asks an informational question about eligibility, documents, fees, or procedures.\n"
        "7. 'service_discovery': User describes a civic/utility/document/welfare/transport problem not yet mapped to a portal.\n"
        "8. 'provide_location': User is providing their Indian state, district, or city.\n"
        "9. 'checkbox_decision' / 'dropdown_decision': A checkbox or dropdown is pending and the user answers it.\n"
        "10. 'select_service' / 'provide_info': User names a supported portal or answers the pending field.\n\n"
        "EXTRACTION & HINDI RULES:\n"
        "- Extract ONLY the clean field value (e.g., from 'My first name is Rahul', extract 'Rahul'; from 'My surname is Kundu', extract 'Kundu').\n"
        "- NEVER include filler words ('I', 'my', 'is', 'first name', 'last name') in extracted_fields.\n"
        "- Preserve original Hindi (Devanagari) or Hinglish field values without translating proper nouns.\n"
        "- For spoken emails like 'oneeka at gmail dot com', normalize to 'oneeka@gmail.com' ONLY when collecting/correcting email.\n\n"
        "PRIVACY & SAFETY RULES:\n"
        "- NEVER extract or store sensitive values (Aadhaar, PAN, mobile/phone, bank account, IFSC, OTP, password).\n"
        "- NEVER invent values, official URLs, or helpline numbers.\n"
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


def format_speech_text(assistant_message: str, language: str = "English") -> str:
    """
    Convert the final assistant response into clean, plain, TTS-ready text using
    Gemini's dedicated speech system prompt, falling back to local cleaning if unavailable.
    Never alters underlying application state or structured data.
    """
    raw = (assistant_message or "").strip()
    if not raw:
        return ""
    llm = get_chat_model(temperature=0.0)
    if llm is None:
        return strip_markdown_for_speech(raw)

    try:
        resp = llm.invoke(
            [
                SystemMessage(content=SPEECH_FORMATTER_SYSTEM_PROMPT),
                HumanMessage(content=f"Target language: {language}\nAssistant response:\n{raw}"),
            ]
        )
        cleaned = str(resp.content or "").strip()
        return cleaned if cleaned else strip_markdown_for_speech(raw)
    except Exception:
        return strip_markdown_for_speech(raw)


def extract_field_with_llm(
    user_message: str,
    field_key: str,
    field_label: str,
    recent_history: list[dict[str, str]],
) -> FieldExtractionResult | None:
    """Use LangChain structured output to extract a clean field value from natural speech."""
    llm = get_chat_model(temperature=0.0)
    if llm is None:
        return None
    sys_msg = SystemMessage(
        content=(
            "Extract ONLY the clean value for the requested form field from the user's natural response.\n"
            "Rules:\n"
            "- Never store the whole sentence.\n"
            "- Never include filler words like 'I', 'my', 'is', 'first name', 'last name', 'surname', 'call me'.\n"
            "- Do not confuse first name, middle name, and last name.\n"
            "- If the response is ambiguous or does not answer the field, set needs_clarification=True and confidence='low'.\n"
        )
    )
    hum_msg = HumanMessage(
        content=json.dumps(
            {
                "target_field": field_key,
                "field_label": field_label,
                "recent_history": recent_history[-4:],
                "user_message": user_message,
            },
            ensure_ascii=False,
        )
    )
    try:
        res = llm.with_structured_output(FieldExtractionResult).invoke([sys_msg, hum_msg])
        if isinstance(res, FieldExtractionResult):
            return res
    except Exception:
        pass
    return None


def discover_unlisted_service_with_llm(
    problem: str,
    state_name: str | None,
    district_or_city: str | None,
) -> dict[str, str] | None:
    """
    Identify responsible Indian government department and level for an unlisted problem.
    Strictly forbidden from inventing URLs or helpline numbers.
    """
    llm = get_chat_model(temperature=0.1)
    if llm is None:
        return None
    sys_msg = SystemMessage(
        content=(
            "You are an Indian citizen-service routing expert.\n"
            "Given a citizen's problem and location (state/district), return ONLY valid JSON with:\n"
            '  "service_category": short category name (e.g. Civic Complaints, Public Utilities, Social Welfare, Documents, Transport),\n'
            '  "responsible_department": likely government department or local municipal body,\n'
            '  "government_level": one of "Central", "State", or "Municipal",\n'
            '  "guidance": concise 2-sentence practical guidance for the citizen.\n'
            "STRICT RULE: NEVER invent URLs, website links, or helpline phone numbers."
        )
    )
    hum_msg = HumanMessage(
        content=json.dumps(
            {"problem": problem, "state": state_name, "district_or_city": district_or_city},
            ensure_ascii=False,
        )
    )
    try:
        resp = llm.invoke([sys_msg, hum_msg])
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(resp.content or "").strip(), flags=re.IGNORECASE | re.DOTALL).strip()
        data = json.loads(raw)
        if isinstance(data, dict) and "responsible_department" in data:
            return data
    except Exception:
        pass
    return None
