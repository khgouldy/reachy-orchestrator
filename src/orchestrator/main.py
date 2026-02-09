import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from orchestrator.config import Settings
from orchestrator.routers import health, conversation, vision, streaming, alerts, narrator, faces, tracker, sound
from orchestrator.services.llm_router import LLMRouter
from orchestrator.services.reachy_client import ReachyClient
from orchestrator.services.conversation import ConversationManager
from orchestrator.services.persistence import PersistenceService
from orchestrator.services.prompt_loader import PromptLoader
from orchestrator.services.stt_service import STTService
from orchestrator.services.tts_service import TTSService
from orchestrator.services.vision_service import VisionService
from orchestrator.services.memory_service import MemoryService
from orchestrator.services.awareness_service import AwarenessService
from orchestrator.services.behavior_engine import BehaviorEngine
from orchestrator.services.tool_executor import ToolExecutor, TOOL_DEFINITIONS
from orchestrator.services.alert_service import AlertService
from orchestrator.services.narrator_service import NarratorService
from orchestrator.services.face_service import FaceService
from orchestrator.services.tracker_service import TrackerService
from orchestrator.services.sound_localizer import SoundLocalizer

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = app.state.settings
    app.state.start_time = time.time()

    # ── Core services ────────────────────────────────────────────────────
    app.state.llm_router = LLMRouter(settings)
    app.state.reachy_client = ReachyClient(
        base_url=settings.agent_url,
        mock=settings.agent_mock,
    )

    # SQLite persistence for conversation history
    persistence = PersistenceService(db_path=settings.db_path)
    await persistence.startup()
    app.state.persistence = persistence

    app.state.conversation_manager = ConversationManager(
        timeout=settings.conversation_timeout,
        max_messages=settings.max_context_messages,
        persistence=persistence,
    )
    app.state.prompt_loader = PromptLoader()
    app.state.system_prompt = app.state.prompt_loader.get(settings.default_prompt_mode)

    # STT (downloads model on first run)
    stt = STTService(settings)
    await stt.startup()
    app.state.stt_service = stt

    # TTS (loads voice model)
    tts = TTSService(settings)
    await tts.startup()
    app.state.tts_service = tts

    # Vision (uses existing Ollama client + reachy client)
    app.state.vision_service = VisionService(
        settings=settings,
        ollama=app.state.llm_router.ollama,
        reachy_client=app.state.reachy_client,
    )

    # ── New services (features 1-10) ────────────────────────────────────

    # Memory service (feature #2: persistent cross-session memory)
    memory: MemoryService | None = None
    if settings.memory_enabled:
        memory = MemoryService(
            db_path=settings.db_path,
            max_context_memories=settings.memory_max_context,
        )
        await memory.startup()
    app.state.memory_service = memory

    # Tool executor (feature #1: LLM function calling)
    tool_executor: ToolExecutor | None = None
    if settings.tool_calling_enabled:
        tool_executor = ToolExecutor(
            reachy_client=app.state.reachy_client,
            memory_service=memory,
        )
        app.state.llm_router.tool_executor = tool_executor
    app.state.tool_executor = tool_executor
    app.state.tool_definitions = TOOL_DEFINITIONS if settings.tool_calling_enabled else []

    # Vision awareness (feature #4: real-time vision loop)
    awareness: AwarenessService | None = None
    if settings.awareness_enabled:
        awareness = AwarenessService(
            ollama=app.state.llm_router.ollama,
            reachy_client=app.state.reachy_client,
            vision_model=settings.ollama_vision_model,
            interval=settings.awareness_interval,
            buffer_size=settings.awareness_buffer_size,
        )
        awareness.start()
    app.state.awareness_service = awareness

    # Alert service (vision-based alerting with notifications)
    alert_svc: AlertService | None = None
    if settings.alerts_enabled and awareness is not None:
        alert_svc = AlertService(
            ollama=app.state.llm_router.ollama,
            text_model=settings.ollama_text_model,
            default_notify_urls=settings.alerts_notify_urls,
            default_cooldown=settings.alerts_cooldown,
            rules_path=settings.alerts_rules_path,
        )
        await alert_svc.startup()
        awareness.on_scene_change(alert_svc.on_scene_change)
    app.state.alert_service = alert_svc

    # Behavior engine (features #5, #6: attention tracking + reactive behaviors)
    behavior: BehaviorEngine | None = None
    if settings.behavior_enabled:
        behavior = BehaviorEngine(
            reachy=app.state.reachy_client,
            awareness=awareness,
            idle_timeout=settings.behavior_idle_timeout,
            curiosity_interval=settings.behavior_curiosity_interval,
        )
        behavior.start()
    app.state.behavior_engine = behavior

    # Narrator service (proactive scene narration)
    narrator: NarratorService | None = None
    if settings.narrator_enabled and awareness is not None:
        narrator = NarratorService(
            ollama=app.state.llm_router.ollama,
            text_model=settings.ollama_text_model,
            tts=tts,
            reachy=app.state.reachy_client,
            awareness=awareness,
            behavior=behavior,
            cooldown=float(settings.narrator_cooldown_seconds),
            significance_threshold=settings.narrator_significance_threshold,
        )
    app.state.narrator_service = narrator

    # Face recognition service (face ID + personalized memory)
    face_svc: FaceService | None = None
    if settings.face_recognition_enabled:
        face_svc = FaceService(
            db_path=settings.db_path,
            reachy_client=app.state.reachy_client,
            similarity_threshold=settings.face_similarity_threshold,
        )
        await face_svc.startup()
        # Wire face service into tool executor for person-tagged memories
        if tool_executor:
            tool_executor.face_service = face_svc
    app.state.face_service = face_svc

    # Visual object tracker (head following via PID control)
    tracker_svc: TrackerService | None = None
    if settings.tracking_enabled:
        tracker_svc = TrackerService(
            reachy=app.state.reachy_client,
            behavior=behavior,
            fps=settings.tracking_fps,
            kp=settings.tracking_pid_kp,
            ki=settings.tracking_pid_ki,
            kd=settings.tracking_pid_kd,
        )
    app.state.tracker_service = tracker_svc

    # Sound source localization (head-sweep audio sampling)
    sound_localizer: SoundLocalizer | None = None
    if settings.sound_localization_enabled:
        sound_localizer = SoundLocalizer(
            reachy=app.state.reachy_client,
            behavior=behavior,
            sweep_positions=settings.sound_localization_sweep_positions,
            threshold_multiplier=settings.sound_localization_threshold,
        )
        await sound_localizer.calibrate()
        sound_localizer.start()
    app.state.sound_localizer = sound_localizer

    logger.info(
        "reachy-orchestrator started",
        port=settings.port,
        agent_mock=settings.agent_mock,
        ollama_url=settings.ollama_url,
        text_model=settings.ollama_text_model,
        features={
            "tool_calling": settings.tool_calling_enabled,
            "memory": settings.memory_enabled,
            "awareness": settings.awareness_enabled,
            "behavior": settings.behavior_enabled,
            "alerts": settings.alerts_enabled,
            "narrator": settings.narrator_enabled,
            "face_recognition": settings.face_recognition_enabled,
            "sound_localization": settings.sound_localization_enabled,
            "tracking": settings.tracking_enabled,
        },
    )

    # Periodic conversation cleanup (every 5 minutes)
    async def _cleanup_loop():
        while True:
            await asyncio.sleep(300)
            n = app.state.conversation_manager.cleanup()
            if n:
                logger.info("conversations_cleaned", purged=n)

    cleanup_task = asyncio.create_task(_cleanup_loop())
    yield

    # ── Shutdown ─────────────────────────────────────────────────────────
    cleanup_task.cancel()
    if tracker_svc:
        tracker_svc.stop()
    if sound_localizer:
        sound_localizer.stop()
    if behavior:
        behavior.stop()
    if awareness:
        awareness.stop()
    if alert_svc:
        await alert_svc.shutdown()
    if face_svc:
        await face_svc.shutdown()
    if memory:
        await memory.shutdown()
    await app.state.persistence.shutdown()
    await app.state.llm_router.close()
    await app.state.reachy_client.close()
    logger.info("reachy-orchestrator shut down")


def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        settings = Settings()

    app = FastAPI(
        title="Reachy Orchestrator",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(conversation.router)
    app.include_router(vision.router)
    app.include_router(streaming.router)
    app.include_router(alerts.router)
    app.include_router(narrator.router)
    app.include_router(faces.router)
    app.include_router(sound.router)
    app.include_router(tracker.router)

    # Serve web dashboard static files
    static_dir = Path(__file__).parent.parent.parent / "web" / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/")
        async def serve_dashboard():
            return FileResponse(str(static_dir / "index.html"))

    return app


app = create_app()
