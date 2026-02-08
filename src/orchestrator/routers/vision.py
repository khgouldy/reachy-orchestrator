"""Vision endpoint: frame -> multimodal LLM description."""

import base64

from fastapi import APIRouter, HTTPException, Request
from orchestrator.models.schemas import VisionRequest, VisionResponse

router = APIRouter()


@router.post("/vision/describe", response_model=VisionResponse)
async def describe_frame(request: Request, req: VisionRequest):
    """Describe what the robot sees using the vision model.

    If frame_base64 is provided, uses that image.
    Otherwise captures a live frame from the agent camera.
    """
    # Check if vision model is available before attempting inference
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

    # Decode provided frame or let the service capture one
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
