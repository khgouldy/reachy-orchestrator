"""WebSocket endpoints for real-time streaming interaction.

WS /ws/conversation  — streaming text conversation (token-by-token)
WS /ws/audio         — full audio pipeline (STT -> LLM stream -> TTS)
"""

import asyncio
import json

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = structlog.get_logger()

router = APIRouter()

DEFAULT_SYSTEM_PROMPT = (
    "You are Reachy, a friendly robot assistant made by Pollen Robotics. "
    "You're helpful, warm, and conversational. Keep your responses concise "
    "for spoken delivery. Adjust response length based on question complexity."
)


def _infer_expression(text: str) -> str:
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


@router.websocket("/ws/conversation")
async def ws_conversation(websocket: WebSocket):
    """Streaming text conversation over WebSocket.

    Client sends JSON::

        {"text": "Hello!", "conversation_id": "optional-id"}

    Server streams back::

        {"type": "token", "text": "Hi"}
        {"type": "token", "text": " there"}
        ...
        {"type": "done", "model_used": "qwen3:8b",
         "conversation_id": "abc123", "expression": "greeting"}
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

            # Conversation context
            conv_mgr = app.state.conversation_manager
            conv = conv_mgr.get_or_create(conversation_id)
            conv.add_message("user", user_text)

            system_prompt = getattr(
                app.state, "system_prompt", DEFAULT_SYSTEM_PROMPT
            )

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

            expression = _infer_expression(response_text)

            # Fire-and-forget: trigger expression on the robot
            if hasattr(app.state, "reachy_client") and expression:
                asyncio.create_task(
                    app.state.reachy_client.expression(expression)
                )

            await websocket.send_json(
                {
                    "type": "done",
                    "model_used": model_used,
                    "conversation_id": conv.id,
                    "expression": expression,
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
        {"type": "token", "text": " there"}
        ...
        {"type": "tts", "audio_base64": "UklGRi..."}
        {"type": "done", "model_used": "qwen3:8b", "expression": "greeting"}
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

            await websocket.send_json({"type": "stt_start"})
            transcribed_text = await stt.transcribe(audio_bytes)

            if not transcribed_text.strip():
                await websocket.send_json({"type": "stt_done", "text": ""})
                await websocket.send_json(
                    {"type": "done", "model_used": "none", "expression": ""}
                )
                continue

            await websocket.send_json(
                {"type": "stt_done", "text": transcribed_text}
            )

            # --- LLM streaming phase ---
            system_prompt = getattr(
                app.state, "system_prompt", DEFAULT_SYSTEM_PROMPT
            )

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

            expression = _infer_expression(response_text)

            # --- TTS phase ---
            tts = app.state.tts_service
            audio_b64 = ""
            if tts.is_available and response_text.strip():
                audio_b64, _sr = await tts.synthesize_base64(response_text)
                if audio_b64:
                    await websocket.send_json(
                        {"type": "tts", "audio_base64": audio_b64}
                    )

            # Fire-and-forget: expression + speak on the robot
            if hasattr(app.state, "reachy_client"):
                if expression:
                    asyncio.create_task(
                        app.state.reachy_client.expression(expression)
                    )
                if audio_b64:
                    asyncio.create_task(
                        app.state.reachy_client.speak(audio_b64)
                    )

            await websocket.send_json(
                {
                    "type": "done",
                    "model_used": model_used,
                    "expression": expression,
                }
            )

    except WebSocketDisconnect:
        logger.info("ws_audio_disconnected")
    except Exception:
        logger.exception("ws_audio_error")
        await websocket.close(code=1011)
