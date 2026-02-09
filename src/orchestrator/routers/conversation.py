"""Conversation endpoint with multi-modal context fusion, tool calling, and memory.

Features integrated:
- #1  LLM function calling (tools for robot control)
- #2  Persistent memory (inject recalled memories into context)
- #4  Vision awareness (inject scene context into system prompt)
- #5  Attention tracking (notify behavior engine of conversation state)
- #8  Multi-modal context fusion (blend vision + memory + conversation)
- #10 Smart expression engine (LLM-driven via tool calling)
"""

import asyncio
import base64
import time

from fastapi import APIRouter, Request
from orchestrator.models.schemas import (
    ConversationRequest, ConversationResponse,
    TranscribeRequest, TranscribeResponse,
    AudioConversationRequest,
    MemoryRequest, MemoryResponse,
)

router = APIRouter()


def _build_enriched_system_prompt(
    base_prompt: str,
    memory_context: str = "",
    awareness_context: str = "",
) -> str:
    """Fuse memory + vision awareness into the system prompt."""
    parts = [base_prompt]
    if memory_context:
        parts.append(f"\n\n{memory_context}")
    if awareness_context:
        parts.append(f"\n\n{awareness_context}")
    if memory_context or awareness_context:
        parts.append(
            "\n\nYou have access to tools for controlling your body (look_at, express, "
            "wiggle_antennas, look_around) and storing memories (remember). Use them "
            "naturally when appropriate — nod when agreeing, look toward things you "
            "describe, remember facts the user shares, and express matching emotions."
        )
    return "\n".join(parts)


@router.post("/conversation/message", response_model=ConversationResponse)
async def handle_message(request: Request, req: ConversationRequest):
    start = time.monotonic()
    app = request.app

    # Get or create conversation (async path restores from DB if needed)
    conv_mgr = app.state.conversation_manager
    conv = await conv_mgr.async_get_or_create(req.conversation_id)
    conv.add_message("user", req.text)
    conv_mgr.persist_message(conv.id, "user", req.text)

    # Notify behavior engine that user is interacting
    behavior = getattr(app.state, "behavior_engine", None)
    if behavior:
        behavior.mark_interaction()

    # Select system prompt based on requested mode
    prompt_loader = getattr(app.state, "prompt_loader", None)
    if prompt_loader is not None:
        base_prompt = prompt_loader.get(req.mode)
    else:
        base_prompt = getattr(app.state, "system_prompt", "")

    # ── Multi-modal context fusion (#8) ──────────────────────────────────
    # Recall relevant memories
    memory_context = ""
    memory_svc = getattr(app.state, "memory_service", None)
    if memory_svc:
        memory_context = await memory_svc.format_context(req.text)

    # Get current scene awareness
    awareness_context = ""
    awareness_svc = getattr(app.state, "awareness_service", None)
    if awareness_svc:
        awareness_context = awareness_svc.format_context()

    system_prompt = _build_enriched_system_prompt(
        base_prompt, memory_context, awareness_context,
    )

    # Optionally capture a frame for vision
    images = None
    if req.include_vision and hasattr(app.state, "reachy_client"):
        frame_bytes = await app.state.reachy_client.capture_frame()
        if frame_bytes:
            images = [frame_bytes]

    # Route to LLM (with tools if enabled)
    llm_router = app.state.llm_router
    context = conv.get_context()
    tools = getattr(app.state, "tool_definitions", None)

    if behavior:
        await behavior.notify_thinking()

    response_text, model_used = await llm_router.route(
        messages=context,
        system_prompt=system_prompt,
        images=images,
        tools=tools if not images else None,  # Don't use tools with vision model
    )
    conv.add_message("assistant", response_text)
    conv_mgr.persist_message(conv.id, "assistant", response_text, model_used=model_used)

    # Generate TTS audio (if available)
    audio_b64 = None
    if hasattr(app.state, "tts_service") and app.state.tts_service.is_available:
        audio_b64, _sr = await app.state.tts_service.synthesize_base64(response_text)

    # Notify behavior engine
    if behavior:
        if audio_b64:
            await behavior.notify_speaking()
        await behavior.notify_done()

    # Fire-and-forget: speak on the robot
    if hasattr(app.state, "reachy_client") and audio_b64:
        asyncio.create_task(app.state.reachy_client.speak(audio_b64))

    elapsed = (time.monotonic() - start) * 1000

    return ConversationResponse(
        text=response_text,
        audio_base64=audio_b64,
        model_used=model_used,
        conversation_id=conv.id,
        latency_ms=round(elapsed),
    )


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

    # Notify behavior engine: user is speaking
    behavior = getattr(app.state, "behavior_engine", None)
    if behavior:
        await behavior.notify_listening()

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
        if behavior:
            await behavior.notify_done()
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
# Memory endpoints
# ---------------------------------------------------------------------------

@router.post("/memory/store")
async def store_memory(request: Request, req: MemoryRequest):
    """Manually store a memory fact."""
    memory = getattr(request.app.state, "memory_service", None)
    if not memory:
        return {"status": "memory service not available"}
    await memory.store(req.fact, req.category)
    return {"status": "stored", "fact": req.fact}


@router.get("/memory/recall", response_model=MemoryResponse)
async def recall_memories(request: Request, query: str = "", limit: int = 10):
    """Recall memories, optionally filtered by query keywords."""
    memory = getattr(request.app.state, "memory_service", None)
    if not memory:
        return MemoryResponse(memories=[], total_count=0)
    memories = await memory.recall(query, limit)
    total = await memory.count()
    return MemoryResponse(memories=memories, total_count=total)


@router.delete("/memory/clear")
async def clear_memories(request: Request):
    """Clear all stored memories."""
    memory = getattr(request.app.state, "memory_service", None)
    if not memory:
        return {"status": "memory service not available"}
    await memory.clear()
    return {"status": "cleared"}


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
