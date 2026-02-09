"""Vision endpoints: describe + OCR document reading.

Feature #7: Document OCR + Visual Q&A
"""

import base64
import time

from fastapi import APIRouter, HTTPException, Request
from orchestrator.models.schemas import (
    VisionRequest, VisionResponse,
    VisionReadRequest, VisionReadResponse,
)

router = APIRouter()

OCR_PROMPT = """\
Read ALL text visible in this image carefully and completely. Include:
- Printed text, handwritten text, labels, signs, screen content
- Preserve formatting where possible (paragraphs, lists, headers)

After reading, provide a brief 1-2 sentence summary of what the document is about.

Format your response as:
TEXT:
[all the text you can read]

SUMMARY:
[brief summary]"""


@router.post("/vision/describe", response_model=VisionResponse)
async def describe_frame(request: Request, req: VisionRequest):
    """Describe what the robot sees using the vision model."""
    settings = request.app.state.settings
    vision_model = settings.ollama_vision_model
    ollama = request.app.state.llm_router.ollama

    available = await ollama.is_available()
    if not available:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not reachable. Is it running?",
        )

    models = await ollama.list_models()
    if vision_model not in models:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Vision model '{vision_model}' is not pulled. "
                f"Run: ollama pull {vision_model}"
            ),
        )

    vision = request.app.state.vision_service

    frame_bytes = None
    if req.frame_base64:
        frame_bytes = base64.b64decode(req.frame_base64)

    description, model_used, latency_ms = await vision.describe(
        prompt=req.prompt,
        frame_bytes=frame_bytes,
    )

    return VisionResponse(
        description=description,
        model_used=model_used,
        latency_ms=round(latency_ms),
    )


@router.post("/vision/read", response_model=VisionReadResponse)
async def read_document(request: Request, req: VisionReadRequest):
    """Read text from a document/book/screen held up to the camera.

    Feature #7: Document OCR + Visual Q&A.
    Uses the vision model's OCR capabilities to extract text, then
    optionally stores the text in conversation context for follow-up questions.
    """
    start = time.monotonic()
    app = request.app
    settings = app.state.settings
    ollama = app.state.llm_router.ollama

    available = await ollama.is_available()
    if not available:
        raise HTTPException(status_code=503, detail="Ollama is not reachable.")

    # Get frame
    frame_bytes = None
    if req.frame_base64:
        frame_bytes = base64.b64decode(req.frame_base64)
    else:
        reachy = app.state.reachy_client
        frame_bytes = await reachy.capture_frame()
        if not frame_bytes:
            raise HTTPException(status_code=503, detail="Could not capture frame.")

    # Run OCR via vision model
    messages = [{"role": "user", "content": req.prompt or OCR_PROMPT}]
    try:
        result = await ollama.chat(
            model=settings.ollama_vision_model,
            messages=messages,
            images=[frame_bytes],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vision model error: {e}")

    # Parse result into text content and summary
    text_content = result
    summary = ""
    if "SUMMARY:" in result:
        parts = result.split("SUMMARY:", 1)
        text_part = parts[0]
        summary = parts[1].strip()
        if "TEXT:" in text_part:
            text_content = text_part.split("TEXT:", 1)[1].strip()
        else:
            text_content = text_part.strip()
    elif "TEXT:" in result:
        text_content = result.split("TEXT:", 1)[1].strip()

    # Store in conversation context for follow-up questions
    conv_mgr = app.state.conversation_manager
    conv = await conv_mgr.async_get_or_create(req.conversation_id)
    conv.add_message("system", f"Document text read from camera:\n{text_content}")

    elapsed = (time.monotonic() - start) * 1000

    return VisionReadResponse(
        text_content=text_content,
        summary=summary or "No summary available.",
        model_used=settings.ollama_vision_model,
        latency_ms=round(elapsed),
        conversation_id=conv.id,
    )
