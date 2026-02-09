import time

from fastapi import APIRouter, Request
from orchestrator.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    settings = request.app.state.settings
    start_time = request.app.state.start_time

    # Check Ollama connectivity
    ollama_connected = False
    models_available = []
    if hasattr(request.app.state, "llm_router"):
        ollama_connected = await request.app.state.llm_router.ollama.is_available()
        if ollama_connected:
            models_available = await request.app.state.llm_router.ollama.list_models()

    # Check agent connectivity
    agent_connected = False
    if hasattr(request.app.state, "reachy_client"):
        agent_connected = await request.app.state.reachy_client.is_connected()

    # Check STT/TTS availability
    stt_available = (hasattr(request.app.state, "stt_service")
                     and request.app.state.stt_service.is_available)
    tts_available = (hasattr(request.app.state, "tts_service")
                     and request.app.state.tts_service.is_available)

    # Vision is available if the vision model is pulled in Ollama
    vision_model = settings.ollama_vision_model
    vision_available = ollama_connected and vision_model in models_available

    # Memory count
    memory_count = 0
    memory_svc = getattr(request.app.state, "memory_service", None)
    if memory_svc:
        memory_count = await memory_svc.count()

    # Awareness and behavior state
    awareness_svc = getattr(request.app.state, "awareness_service", None)
    awareness_active = bool(awareness_svc and awareness_svc.enabled)

    behavior = getattr(request.app.state, "behavior_engine", None)
    behavior_state = behavior.state.value if behavior else "disabled"

    # Available prompt modes
    prompt_loader = getattr(request.app.state, "prompt_loader", None)
    available_modes = prompt_loader.list_modes() if prompt_loader else []

    return HealthResponse(
        status="ok",
        agent_connected=agent_connected,
        ollama_connected=ollama_connected,
        stt_available=stt_available,
        tts_available=tts_available,
        vision_available=vision_available,
        memory_count=memory_count,
        awareness_active=awareness_active,
        behavior_state=behavior_state,
        models_available=models_available,
        available_modes=available_modes,
        uptime_seconds=time.time() - start_time,
    )
