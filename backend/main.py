from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from dotenv import load_dotenv

from app.api_local import submit_record
from app.services.history_service import get_patient_history
from brain_of_the_doctor import GroqLLMClient
from voice_of_the_doctor import text_to_speech_with_elevenlabs


ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT_DIR / "frontend"
STATIC_AUDIO_DIR = ROOT_DIR / "static" / "audio"

load_dotenv(override=True)


def _get_llm_client() -> Optional[GroqLLMClient]:
    """Create LLM client if API key is available, otherwise return None."""
    try:
        load_dotenv(override=True)
        api_key = os.environ.get("GROQ_API_KEY")
        if api_key and api_key != "your_groq_api_key_here" and api_key.strip():
            return GroqLLMClient(api_key=api_key)
    except Exception:
        return None
    return None


def _clean_text_for_speech(text: str) -> str:
    """Lightly clean text so it sounds natural when spoken."""
    if not text:
        return ""

    import re

    step_pattern = r"(Step\s+\d+)"
    steps = re.findall(step_pattern, text, re.IGNORECASE)
    step_placeholders: Dict[str, str] = {}
    for i, step in enumerate(steps):
        placeholder = f"__STEP_{i}__"
        step_placeholders[placeholder] = step
        text = text.replace(step, placeholder)

    text = text.replace(" - ", ", ")
    text = text.replace("—", ", ")
    text = text.replace("–", ", ")
    text = text.replace("\n", ". ")
    text = text.replace(":", ". ")
    text = text.replace(";", ". ")

    text = text.replace("•", "")
    text = re.sub(r"\s+-\s+", " ", text)
    text = text.replace("* ", "")

    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\.\s*\.", ".", text)

    text = re.sub(r"\([^)]*\)", "", text)

    text = text.replace(
        "LIKELY CONDITION:", "Based on what I see, the likely condition is"
    )
    text = text.replace("CARE INSTRUCTIONS:", "Here's what you should do")
    text = text.replace(
        "WARNING SIGNS — SEEK CARE IF:", "Please seek immediate care if you notice"
    )
    text = text.replace("SPECIAL PRECAUTIONS:", "Also keep in mind")

    for placeholder, step in step_placeholders.items():
        text = text.replace(placeholder, step)

    return text.strip()


def _format_doctor_text(
    fusion_result: Dict[str, Any], action_result: Dict[str, Any]
) -> str:
    if not fusion_result:
        return "I could not generate an assessment from the information provided."

    diag = fusion_result.get("preliminary_diagnosis", "")
    plan = fusion_result.get("recommended_treatment", "")
    safety = fusion_result.get("safety_notes", "")
    triage = action_result.get("triage_action", "monitor_closely_and_seek_care_if_worse")

    text = f"{diag}. {plan} "
    if safety:
        text += f"Also important: {safety} "
    text += f"My overall recommendation is to {triage.replace('_', ' ')}."

    return text


def _build_chat_initial_state(
    fusion_result: Dict[str, Any],
    transcript: str,
    existing_state: Dict[str, Any],
) -> Dict[str, Any]:
    state = dict(existing_state or {})

    state["initial_assessment"] = {
        "diagnosis": fusion_result.get("preliminary_diagnosis", ""),
        "treatment": fusion_result.get("recommended_treatment", ""),
        "medicine": fusion_result.get("medicine_constituents", []),
        "safety": fusion_result.get("safety_notes", ""),
        "reasoning": fusion_result.get("reasoning", ""),
        "image_summary": state.get("image_summary", ""),
        "transcript": transcript,
    }

    initial_greeting = (
        "Hello! I've completed my initial assessment of your case.\n\n"
        f"Diagnosis: {fusion_result.get('preliminary_diagnosis', 'Assessment completed')}\n\n"
        "I've prepared a treatment plan for you. You can see the details in the assessment results.\n\n"
        "Feel free to ask me any questions about your diagnosis, treatment plan, medications, "
        "symptoms to watch for, or when to seek additional care.\n\n"
        "How can I help you today?"
    )

    state["chat_history"] = [{"role": "assistant", "content": initial_greeting}]
    return state


def _chat_with_doctor(
    message: str,
    chat_history: List[Dict[str, str]],
    session_state: Dict[str, Any],
) -> Dict[str, Any]:
    if not message or not message.strip():
        return {"chat_history": chat_history, "session_state": session_state}

    if not session_state or not session_state.get("initial_assessment"):
        chat_history = list(chat_history or [])
        chat_history.append({"role": "user", "content": message})
        chat_history.append(
            {
                "role": "assistant",
                "content": "Please first submit your medical image and/or audio description for analysis.",
            }
        )
        session_state["chat_history"] = chat_history
        return {"chat_history": chat_history, "session_state": session_state}

    llm_client = _get_llm_client()
    initial = session_state["initial_assessment"]

    conversation_context = ""
    if chat_history and len(chat_history) > 1:
        conversation_context = "\n\nPREVIOUS CONVERSATION:\n"
        for msg in chat_history:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                conversation_context += f"Patient: {content}\n"
            elif role == "assistant":
                conversation_context += f"Doctor: {content}\n"

    context = f"""
You are a highly experienced, board-certified medical doctor with expertise across all medical specialties.

INITIAL ASSESSMENT CONTEXT:
- Diagnosis: {initial.get('diagnosis', 'Not specified')}
- Treatment Plan: {initial.get('treatment', 'Not specified')}
- Medicine Constituents: {', '.join(initial.get('medicine', []))}
- Safety Notes: {initial.get('safety', 'Not specified')}
- Clinical Reasoning: {initial.get('reasoning', 'Not specified')}
- Image Findings: {initial.get('image_summary', 'No image provided')}
- Patient's Initial Description: {initial.get('transcript', 'No description provided')}
{conversation_context}

PATIENT'S CURRENT QUESTION:
{message}

INSTRUCTIONS:
1. Answer the patient's question based on the initial assessment context and conversation history above.
2. Provide clear, professional medical guidance that is specific to their condition.
3. Be empathetic, warm, and reassuring.
4. Reference the initial diagnosis and treatment plan when relevant.
5. If asked about medications, explain proper use, dosages, and expectations.
6. If asked about symptoms, relate them to the initial assessment and explain what they mean.
7. For true life-threatening emergencies, recommend immediate emergency care. For other conditions, provide direct treatment guidance yourself.
8. Keep responses concise but comprehensive (2–5 sentences).
9. Use natural, conversational language, as if speaking directly to the patient.
10. Do NOT use bullet points or formatting; respond in flowing sentences.
"""

    if llm_client:
        try:
            doctor_response = llm_client.generate(context)
            if doctor_response.startswith("{"):
                try:
                    parsed = json.loads(doctor_response)
                    doctor_response = parsed.get(
                        "response", parsed.get("answer", doctor_response)
                    )
                except Exception:
                    pass
        except Exception:
            doctor_response = (
                "I'm having trouble processing your question right now. "
                "Please try rephrasing it or consult in person if this feels urgent."
            )
    else:
        doctor_response = (
            f"Based on your initial assessment showing {initial.get('diagnosis', 'your condition')}, "
            "I recommend following the treatment plan provided. For detailed concerns, "
            "please consult with a healthcare provider in person if this feels urgent."
        )

    chat_history = list(chat_history or [])
    chat_history.append({"role": "user", "content": message})
    chat_history.append({"role": "assistant", "content": doctor_response})
    session_state["chat_history"] = chat_history

    return {"chat_history": chat_history, "session_state": session_state}


app = FastAPI(title="AI Doctor Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    STATIC_AUDIO_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(
    audio: Optional[UploadFile] = File(default=None),
    image: Optional[UploadFile] = File(default=None),
    patient_id: Optional[str] = Form(default=None),
    patient_name: Optional[str] = Form(default=None),
    age: Optional[str] = Form(default=None),
    sex: Optional[str] = Form(default=None),
    date_of_birth: Optional[str] = Form(default=None),
    phone_no: Optional[str] = Form(default=None),
    address: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    audio_path: Optional[str] = None
    image_path: Optional[str] = None

    if audio is not None:
        suffix = Path(audio.filename or "audio").suffix or ".wav"
        audio_file = ROOT_DIR / "uploads" / f"audio_{uuid4().hex}{suffix}"
        audio_file.parent.mkdir(parents=True, exist_ok=True)
        content = await audio.read()
        audio_file.write_bytes(content)
        audio_path = str(audio_file)

    if image is not None:
        suffix = Path(image.filename or "image").suffix or ".png"
        image_file = ROOT_DIR / "uploads" / f"image_{uuid4().hex}{suffix}"
        image_file.parent.mkdir(parents=True, exist_ok=True)
        content = await image.read()
        image_file.write_bytes(content)
        image_path = str(image_file)

    llm_client: Optional[GroqLLMClient] = _get_llm_client()

    result = submit_record(
        audio_filepath=audio_path,
        image_filepath=image_path,
        patient_id=patient_id or None,
        llm_client=llm_client,
        patient_name=patient_name or None,
        age=age or None,
        sex=sex or None,
        phone_no=phone_no or None,
        address=address or None,
        date_of_birth=date_of_birth or None,
    )

    transcript = result["transcript"]
    fusion_result = result["fusion_result"]
    action_result = result["action_result"]

    doctor_text = _format_doctor_text(fusion_result, action_result)
    treatment = fusion_result.get("recommended_treatment", "")
    medicine = fusion_result.get("medicine_constituents", [])
    safety_notes = fusion_result.get("safety_notes", "")

    session_state = result["session_state"]
    session_state = _build_chat_initial_state(fusion_result, transcript, session_state)

    audio_url: Optional[str] = None
    try:
        cleaned = _clean_text_for_speech(doctor_text)
        if cleaned:
            STATIC_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            out_file = STATIC_AUDIO_DIR / f"doctor_{uuid4().hex}.mp3"
            audio_output_path = text_to_speech_with_elevenlabs(
                input_text=cleaned, output_filepath=str(out_file)
            )
            if audio_output_path and Path(audio_output_path).is_file():
                rel = Path(audio_output_path).relative_to(ROOT_DIR)
                audio_url = f"/{rel.as_posix()}"
    except Exception:
        audio_url = None

    return {
        "transcript": transcript,
        "doctor_text": doctor_text,
        "treatment": treatment,
        "medicine": medicine,
        "safety_notes": safety_notes,
        "final_confidence": action_result.get("final_confidence", 0.0),
        "triage_action": action_result.get("triage_action", ""),
        "chat_history": session_state.get("chat_history", []),
        "audio_url": audio_url,
        "session_state": session_state,
    }


@app.post("/api/chat")
async def chat(payload: Dict[str, Any]) -> Dict[str, Any]:
    message = str(payload.get("message", "") or "")
    chat_history = payload.get("chat_history") or []
    session_state = payload.get("session_state") or {}
    if not isinstance(chat_history, list):
        chat_history = []
    if not isinstance(session_state, dict):
        session_state = {}
    return _chat_with_doctor(message, chat_history, session_state)


@app.get("/api/history/{patient_id}")
async def history(patient_id: str) -> Dict[str, Any]:
    patient_id = (patient_id or "").strip()
    if not patient_id:
        return {"history": "Please enter a Patient ID to view history."}

    visits = get_patient_history(patient_id, limit=50)
    if not visits:
        return {"history": f"No history found for Patient ID: {patient_id}"}

    lines: List[str] = []
    lines.append(f"Patient History: {patient_id}")
    lines.append(f"Total Visits: {len(visits)}")
    lines.append("")

    for i, visit in enumerate(visits, 1):
        fusion = visit.get("fusion_result", {})
        timestamp = visit.get("timestamp", "Unknown date")
        transcript = visit.get("transcript", "No description provided")
        image_summary = visit.get("image_summary", "No image analysis")
        if len(image_summary) > 300:
            image_summary = image_summary[:300] + "..."

        patient_name = visit.get("patient_name", "")
        age = visit.get("age", "")
        sex = visit.get("sex", "")
        phone_no = visit.get("phone_no", "")
        address = visit.get("address", "")
        date_of_birth = visit.get("date_of_birth", "")
        diagnosis = visit.get("diagnosis", "") or fusion.get(
            "preliminary_diagnosis", "No diagnosis available"
        )

        treatment = fusion.get("recommended_treatment", "No treatment plan available")
        medications = fusion.get("medicine_constituents", [])
        safety_notes = fusion.get("safety_notes", "No safety notes")
        reasoning = fusion.get("reasoning", "No clinical reasoning available")
        confidence = fusion.get("confidence", 0.0)

        lines.append(f"Visit #{i} - {timestamp}")
        if patient_name or age or sex:
            parts = []
            if patient_name:
                parts.append(f"Name: {patient_name}")
            if age:
                parts.append(f"Age: {age}")
            if sex:
                parts.append(f"Sex: {sex}")
            if date_of_birth:
                parts.append(f"Date of Birth: {date_of_birth}")
            if phone_no:
                parts.append(f"Phone: {phone_no}")
            if address:
                parts.append(f"Address: {address}")
            lines.append("; ".join(parts))
        lines.append(f"Diagnosis: {diagnosis}")
        lines.append(f"Patient Description: {transcript}")
        lines.append(f"Image Analysis: {image_summary}")
        lines.append(f"Treatment Plan: {treatment}")
        if medications:
            lines.append("Medications:")
            for med in medications:
                lines.append(f"- {med}")
        if safety_notes:
            lines.append(f"Safety Notes: {safety_notes}")
        if reasoning:
            lines.append(f"Clinical Reasoning: {reasoning}")
        lines.append(f"Confidence Score: {confidence:.2f}")
        lines.append("")

    return {"history": "\n".join(lines)}


@app.get("/static/audio/{filename}")
async def get_audio(filename: str) -> FileResponse:
    file_path = STATIC_AUDIO_DIR / filename
    return FileResponse(str(file_path), media_type="audio/mpeg")


if FRONTEND_DIR.exists():
    app.mount(
        "/frontend",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:  # type: ignore[valid-type]
        return RedirectResponse(url="/frontend/")

