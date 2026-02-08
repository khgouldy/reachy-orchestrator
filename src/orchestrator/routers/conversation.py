"""Main conversation endpoint: text in -> LLM response + expression out.

Also provides:
- POST /transcribe — standalone STT (audio -> text)
- POST /conversation/audio — full audio pipeline (audio -> STT -> LLM -> TTS -> audio)
- GET /conversation/history/{conversation_id} — message history from DB
- GET /conversation/list — recent conversation summaries
"""

import asyncio
import base64
import time

from fastapi import APIRouter, Request
from orchestrator.models.schemas import (
    ConversationRequest, ConversationResponse,
    TranscribeRequest, TranscribeResponse,
    AudioConversationRequest,
)

router = APIRouter()

@router.post("/conversation/message", response_model=ConversationResponse)
async def handle_message(request: Request, req: ConversationRequest):
    start = time.monotonic()
    app = request.app

    # Get or create conversation (async path restores from DB if needed)
    conv_mgr = app.state.conversation_manager
    conv = await conv_mgr.async_get_or_create(req.conversation_id)
    conv.add_message("user", req.text)
    conv_mgr.persist_message(conv.id, "user", req.text)

    # Select system prompt based on requested mode
    prompt_loader = getattr(app.state, "prompt_loader", None)
    if prompt_loader is not None:
        system_prompt = prompt_loader.get(req.mode)
    else:
        system_prompt = getattr(app.state, "system_prompt", "")

    # Optionally capture a frame for vision
    images = None
    if req.include_vision and hasattr(app.state, "reachy_client"):
        frame_bytes = await app.state.reachy_client.capture_frame()
        if frame_bytes:
            images = [frame_bytes]

    # Route to LLM
    llm_router = app.state.llm_router
    context = conv.get_context()
    response_text, model_used = await llm_router.route(
        messages=context,
        system_prompt=system_prompt,
        images=images,
    )
    conv.add_message("assistant", response_text)
    conv_mgr.persist_message(conv.id, "assistant", response_text, model_used=model_used)

    # Infer expression from response
    expression = _infer_expression(response_text)

    # Generate TTS audio (if available)
    audio_b64 = None
    if hasattr(app.state, "tts_service") and app.state.tts_service.is_available:
        audio_b64, _sr = await app.state.tts_service.synthesize_base64(response_text)

    # Fire-and-forget: trigger expression + speak on the robot
    if hasattr(app.state, "reachy_client"):
        if expression:
            asyncio.create_task(app.state.reachy_client.expression(expression))
        if audio_b64:
            asyncio.create_task(app.state.reachy_client.speak(audio_b64))

    elapsed = (time.monotonic() - start) * 1000

    return ConversationResponse(
        text=response_text,
        audio_base64=audio_b64,
        expression=expression,
        model_used=model_used,
        conversation_id=conv.id,
        latency_ms=round(elapsed),
    )


def _infer_expression(text: str) -> str | None:
    """Simple keyword-based expression inference.

    Maps LLM response content to robot expressions.
    """
    lower = text.lower()
    if any(w in lower for w in ["yes", "sure", "absolutely", "correct", "right"]):
        return "nod_yes"
    if any(w in lower for w in ["no", "don't", "can't", "won't", "not"]):
        return "shake_no"
    if any(w in lower for w in ["think", "consider", "hmm", "let me", "interesting"]):
        return "thinking"
    if any(w in lower for w in ["sorry", "unfortunately", "sad", "afraid"]):
        return "sad"
    if any(w in lower for w in ["confused", "unclear", "not sure"]):
        return "confused"
    if any(w in lower for w in ["hello", "hi", "hey", "greetings"]):
        return "greeting"
    return "happy"


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(request: Request, req: TranscribeRequest):
    """Standalone STT: audio -> text."""
    start = time.monotonic()
    stt = request.app.state.stt_service
    if not stt.is_available:
        return TranscribeResponse(text="", latency_ms=0)

    audio_bytes = base64.b64decode(req.audio_base64)
    text = await stt.transcribe(audio_bytes, req.sample_rate)
    elapsed = (time.monotonic() - start) * 1000
    return TranscribeResponse(text=text, latency_ms=round(elapsed))


@router.post("/conversation/audio", response_model=ConversationResponse)
async def handle_audio_message(request: Request, req: AudioConversationRequest):
    """Full audio pipeline: audio -> STT -> LLM -> TTS -> response."""
    start = time.monotonic()
    app = request.app

    # Step 1: Transcribe audio to text
    stt = app.state.stt_service
    if not stt.is_available:
        return ConversationResponse(
            text="STT not available",
            model_used="none",
            conversation_id="",
            latency_ms=0,
        )

    audio_bytes = base64.b64decode(req.audio_base64)
    text = await stt.transcribe(audio_bytes, req.sample_rate)

    if not text.strip():
        return ConversationResponse(
            text="",
            model_used="none",
            conversation_id=req.conversation_id or "",
            latency_ms=round((time.monotonic() - start) * 1000),
        )

    # Step 2: Route through the text conversation handler
    text_req = ConversationRequest(
        text=text,
        include_vision=req.include_vision,
        conversation_id=req.conversation_id,
        mode=req.mode,
    )
    return await handle_message(request, text_req)


# ---------------------------------------------------------------------------
# History endpoints (read from SQLite persistence)
# ---------------------------------------------------------------------------

@router.get("/conversation/history/{conversation_id}")
async def get_conversation_history(request: Request, conversation_id: str, limit: int = 20):
    """Return message history for a conversation from the database."""
    persistence = getattr(request.app.state, "persistence", None)
    if persistence is None:
        return {"conversation_id": conversation_id, "messages": []}
    messages = await persistence.get_history(conversation_id, limit=limit)
    return {"conversation_id": conversation_id, "messages": messages}


@router.get("/conversation/list")
async def list_conversations(request: Request, limit: int = 50):
    """Return summaries of recent conversations."""
    persistence = getattr(request.app.state, "persistence", None)
    if persistence is None:
        return {"conversations": []}
    conversations = await persistence.list_conversations(limit=limit)
    return {"conversations": conversations}
