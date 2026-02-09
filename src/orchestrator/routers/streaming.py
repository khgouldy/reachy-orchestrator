"""WebSocket endpoints for real-time streaming interaction.

WS /ws/conversation      — streaming text conversation (token-by-token)
WS /ws/audio             — full audio pipeline (STT -> LLM stream -> TTS)
WS /ws/listen            — continuous listening mode (VAD + STT + LLM + TTS loop)
WS /ws/awareness         — live scene awareness feed

Features integrated:
- #1  Tool calling (used in non-streaming route fallback)
- #3  Continuous listening pipeline with VAD
- #4  Real-time vision awareness streaming
- #5  Attention tracking (behavior engine notifications)
- #8  Multi-modal context fusion
"""

import asyncio
import json

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from orchestrator.models.schemas import BehaviorStateResponse

logger = structlog.get_logger()

router = APIRouter()


def _build_enriched_system_prompt(base_prompt, memory_svc, awareness_svc, user_text=""):
    """Build system prompt enriched with memory and awareness context (sync parts)."""
    parts = [base_prompt]

    # Awareness context is sync
    if awareness_svc:
        ctx = awareness_svc.format_context()
        if ctx:
            parts.append(f"\n\n{ctx}")

    if parts != [base_prompt]:
        parts.append(
            "\n\nYou have access to tools for controlling your body. Use them "
            "naturally when appropriate."
        )
    return "\n".join(parts)


@router.websocket("/ws/conversation")
async def ws_conversation(websocket: WebSocket):
    """Streaming text conversation over WebSocket.

    Client sends JSON::

        {"text": "Hello!", "conversation_id": "optional-id", "mode": "conversational"}

    Server streams back::

        {"type": "token", "text": "Hi"}
        ...
        {"type": "done", "model_used": "qwen3:8b",
         "conversation_id": "abc123"}
    """
    await websocket.accept()
    app = websocket.app

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json(
                    {"type": "error", "text": "Invalid JSON"}
                )
                continue

            user_text = msg.get("text", "").strip()
            if not user_text:
                await websocket.send_json(
                    {"type": "error", "text": "Empty message"}
                )
                continue

            conversation_id = msg.get("conversation_id")
            mode = msg.get("mode", "conversational")

            # Conversation context
            conv_mgr = app.state.conversation_manager
            conv = conv_mgr.get_or_create(conversation_id)
            conv.add_message("user", user_text)

            # Notify behavior engine
            behavior = getattr(app.state, "behavior_engine", None)
            if behavior:
                behavior.mark_interaction()
                await behavior.notify_thinking()

            # Build enriched system prompt
            prompt_loader = getattr(app.state, "prompt_loader", None)
            base_prompt = prompt_loader.get(mode) if prompt_loader else ""

            awareness_svc = getattr(app.state, "awareness_service", None)
            memory_svc = getattr(app.state, "memory_service", None)

            system_prompt = _build_enriched_system_prompt(
                base_prompt, memory_svc, awareness_svc, user_text,
            )
            # Async: inject memory context
            if memory_svc:
                mem_ctx = await memory_svc.format_context(user_text)
                if mem_ctx:
                    system_prompt = system_prompt + f"\n\n{mem_ctx}"

            # Stream LLM response
            llm_router = app.state.llm_router
            context = conv.get_context()
            full_response = []
            model_used = ""

            async for token, model_name in llm_router.route_stream(
                messages=context,
                system_prompt=system_prompt,
            ):
                model_used = model_name
                full_response.append(token)
                await websocket.send_json({"type": "token", "text": token})

            response_text = "".join(full_response)
            conv.add_message("assistant", response_text)

            if behavior:
                await behavior.notify_done()

            await websocket.send_json(
                {
                    "type": "done",
                    "model_used": model_used,
                    "conversation_id": conv.id,
                }
            )

    except WebSocketDisconnect:
        logger.info("ws_conversation_disconnected")
    except Exception:
        logger.exception("ws_conversation_error")
        await websocket.close(code=1011)


@router.websocket("/ws/audio")
async def ws_audio(websocket: WebSocket):
    """Full streaming audio pipeline over WebSocket.

    Client sends binary audio data (16 kHz PCM float32 or WAV).

    Server streams back JSON frames::

        {"type": "stt_start"}
        {"type": "stt_done", "text": "Hello robot"}
        {"type": "token", "text": "Hi"}
        ...
        {"type": "tts", "audio_base64": "UklGRi..."}
        {"type": "done", "model_used": "qwen3:8b"}
    """
    await websocket.accept()
    app = websocket.app

    try:
        while True:
            audio_bytes = await websocket.receive_bytes()

            # --- STT phase ---
            stt = app.state.stt_service
            if not stt.is_available:
                await websocket.send_json(
                    {"type": "error", "text": "STT not available"}
                )
                continue

            behavior = getattr(app.state, "behavior_engine", None)
            if behavior:
                await behavior.notify_listening()

            await websocket.send_json({"type": "stt_start"})
            transcribed_text = await stt.transcribe(audio_bytes)

            if not transcribed_text.strip():
                await websocket.send_json({"type": "stt_done", "text": ""})
                await websocket.send_json(
                    {"type": "done", "model_used": "none"}
                )
                if behavior:
                    await behavior.notify_done()
                continue

            await websocket.send_json(
                {"type": "stt_done", "text": transcribed_text}
            )

            if behavior:
                behavior.mark_interaction()
                await behavior.notify_thinking()

            # --- LLM streaming phase (with context fusion) ---
            prompt_loader = getattr(app.state, "prompt_loader", None)
            base_prompt = prompt_loader.get("conversational") if prompt_loader else ""

            awareness_svc = getattr(app.state, "awareness_service", None)
            memory_svc = getattr(app.state, "memory_service", None)

            system_prompt = _build_enriched_system_prompt(
                base_prompt, memory_svc, awareness_svc, transcribed_text,
            )
            if memory_svc:
                mem_ctx = await memory_svc.format_context(transcribed_text)
                if mem_ctx:
                    system_prompt = system_prompt + f"\n\n{mem_ctx}"

            conv_mgr = app.state.conversation_manager
            conv = conv_mgr.get_or_create()
            conv.add_message("user", transcribed_text)

            llm_router = app.state.llm_router
            context = conv.get_context()
            full_response = []
            model_used = ""

            async for token, model_name in llm_router.route_stream(
                messages=context,
                system_prompt=system_prompt,
            ):
                model_used = model_name
                full_response.append(token)
                await websocket.send_json({"type": "token", "text": token})

            response_text = "".join(full_response)
            conv.add_message("assistant", response_text)

            # --- TTS phase ---
            tts = app.state.tts_service
            audio_b64 = ""
            if tts.is_available and response_text.strip():
                if behavior:
                    await behavior.notify_speaking()
                audio_b64, _sr = await tts.synthesize_base64(response_text)
                if audio_b64:
                    await websocket.send_json(
                        {"type": "tts", "audio_base64": audio_b64}
                    )

            # Fire-and-forget: speak on the robot
            if hasattr(app.state, "reachy_client") and audio_b64:
                asyncio.create_task(app.state.reachy_client.speak(audio_b64))

            if behavior:
                await behavior.notify_done()

            await websocket.send_json(
                {
                    "type": "done",
                    "model_used": model_used,
                }
            )

    except WebSocketDisconnect:
        logger.info("ws_audio_disconnected")
    except Exception:
        logger.exception("ws_audio_error")
        await websocket.close(code=1011)


@router.websocket("/ws/listen")
async def ws_continuous_listen(websocket: WebSocket):
    """Continuous listening pipeline (Feature #3).

    Client sends a continuous stream of audio chunks (binary, 16kHz PCM/WAV).
    The server uses VAD to detect speech boundaries, transcribes complete
    utterances, processes them through the LLM, and returns both text and
    TTS audio.

    Unlike /ws/audio which processes one discrete recording at a time,
    this endpoint handles an ongoing audio stream — the client just keeps
    sending mic data and the server figures out when someone is speaking.

    Client -> binary audio chunks (recommended: 0.5-1s chunks)
    Server -> {"type": "vad_speech_start"}
    Server -> {"type": "stt_done", "text": "..."}
    Server -> {"type": "token", "text": "..."}
    Server -> {"type": "tts", "audio_base64": "..."}
    Server -> {"type": "done", ...}
    """
    await websocket.accept()
    app = websocket.app

    stt = app.state.stt_service
    if not stt.is_available:
        await websocket.send_json({"type": "error", "text": "STT not available"})
        await websocket.close()
        return

    # Audio buffer for accumulating chunks until VAD detects speech end
    audio_buffer = bytearray()
    is_speaking = False
    silence_chunks = 0
    SILENCE_THRESHOLD = 3  # chunks of silence before we consider speech done

    conv_mgr = app.state.conversation_manager
    conv = conv_mgr.get_or_create()

    try:
        while True:
            audio_chunk = await websocket.receive_bytes()
            audio_buffer.extend(audio_chunk)

            # Simple energy-based VAD on the chunk
            chunk_has_speech = _detect_speech_energy(audio_chunk)

            if chunk_has_speech:
                if not is_speaking:
                    is_speaking = True
                    silence_chunks = 0
                    await websocket.send_json({"type": "vad_speech_start"})

                    behavior = getattr(app.state, "behavior_engine", None)
                    if behavior:
                        await behavior.notify_listening()
                silence_chunks = 0
            else:
                if is_speaking:
                    silence_chunks += 1
                    if silence_chunks >= SILENCE_THRESHOLD:
                        # Speech ended — process the accumulated audio
                        is_speaking = False
                        silence_chunks = 0

                        await websocket.send_json({"type": "vad_speech_end"})

                        # Transcribe
                        text = await stt.transcribe(bytes(audio_buffer))
                        audio_buffer.clear()

                        if not text.strip():
                            await websocket.send_json({"type": "stt_done", "text": ""})
                            continue

                        await websocket.send_json({"type": "stt_done", "text": text})

                        behavior = getattr(app.state, "behavior_engine", None)
                        if behavior:
                            behavior.mark_interaction()
                            await behavior.notify_thinking()

                        # Build enriched system prompt
                        prompt_loader = getattr(app.state, "prompt_loader", None)
                        base_prompt = prompt_loader.get("conversational") if prompt_loader else ""
                        awareness_svc = getattr(app.state, "awareness_service", None)
                        memory_svc = getattr(app.state, "memory_service", None)
                        system_prompt = _build_enriched_system_prompt(
                            base_prompt, memory_svc, awareness_svc, text,
                        )
                        if memory_svc:
                            mem_ctx = await memory_svc.format_context(text)
                            if mem_ctx:
                                system_prompt = system_prompt + f"\n\n{mem_ctx}"

                        conv.add_message("user", text)
                        context = conv.get_context()

                        # Stream LLM response
                        llm_router = app.state.llm_router
                        full_response = []
                        model_used = ""
                        async for token, model_name in llm_router.route_stream(
                            messages=context, system_prompt=system_prompt,
                        ):
                            model_used = model_name
                            full_response.append(token)
                            await websocket.send_json({"type": "token", "text": token})

                        response_text = "".join(full_response)
                        conv.add_message("assistant", response_text)

                        # TTS
                        tts = app.state.tts_service
                        if tts.is_available and response_text.strip():
                            if behavior:
                                await behavior.notify_speaking()
                            audio_b64, _sr = await tts.synthesize_base64(response_text)
                            if audio_b64:
                                await websocket.send_json(
                                    {"type": "tts", "audio_base64": audio_b64}
                                )
                                if hasattr(app.state, "reachy_client"):
                                    asyncio.create_task(
                                        app.state.reachy_client.speak(audio_b64)
                                    )

                        if behavior:
                            await behavior.notify_done()

                        await websocket.send_json({
                            "type": "done",
                            "model_used": model_used,
                            "conversation_id": conv.id,
                        })
                else:
                    # Not speaking and no speech detected — keep buffer reasonable
                    if len(audio_buffer) > 320000:  # ~10s at 16kHz 16-bit
                        audio_buffer = audio_buffer[-160000:]

    except WebSocketDisconnect:
        logger.info("ws_listen_disconnected")
    except Exception:
        logger.exception("ws_listen_error")
        await websocket.close(code=1011)


def _detect_speech_energy(chunk: bytes, threshold: float = 500.0) -> bool:
    """Simple energy-based voice activity detection.

    Computes RMS energy of raw audio bytes (assumed 16-bit PCM, 16kHz).
    Returns True if energy exceeds threshold.
    """
    import numpy as np
    if len(chunk) < 4:
        return False
    try:
        samples = np.frombuffer(chunk, dtype=np.int16)
        if len(samples) == 0:
            return False
        rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2))
        return rms > threshold
    except Exception:
        return False


# ── Awareness stream (Feature #4) ────────────────────────────────────────

@router.websocket("/ws/awareness")
async def ws_awareness(websocket: WebSocket):
    """Stream live scene awareness updates to the client.

    Server pushes scene snapshots as they're captured::

        {"type": "scene", "description": "...", "has_person": true, "age_seconds": 0}
    """
    await websocket.accept()
    app = websocket.app
    awareness = getattr(app.state, "awareness_service", None)

    if not awareness:
        await websocket.send_json({"type": "error", "text": "Awareness not enabled"})
        await websocket.close()
        return

    last_sent = None
    try:
        while True:
            latest = awareness.latest
            if latest and latest != last_sent:
                await websocket.send_json({
                    "type": "scene",
                    "description": latest.description,
                    "has_person": latest.has_person,
                    "has_text": latest.has_text,
                    "age_seconds": round(latest.age_seconds),
                })
                last_sent = latest
            await asyncio.sleep(2.0)
    except WebSocketDisconnect:
        logger.info("ws_awareness_disconnected")
    except Exception:
        logger.exception("ws_awareness_error")


# ── Behavior state endpoint ──────────────────────────────────────────────

@router.get("/behavior/state", response_model=BehaviorStateResponse)
async def get_behavior_state(request):
    """Get current behavior engine state."""
    app = request.app
    behavior = getattr(app.state, "behavior_engine", None)
    awareness = getattr(app.state, "awareness_service", None)

    if not behavior:
        return BehaviorStateResponse(
            state="disabled",
            enabled=False,
            awareness_enabled=bool(awareness and awareness.enabled),
            person_detected=bool(awareness and awareness.person_detected),
        )

    latest = awareness.latest if awareness else None
    return BehaviorStateResponse(
        state=behavior.state.value,
        enabled=behavior.enabled,
        awareness_enabled=bool(awareness and awareness.enabled),
        person_detected=bool(awareness and awareness.person_detected),
        latest_scene=latest.description if latest else None,
    )
