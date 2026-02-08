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
from orchestrator.routers import health, conversation, vision, streaming
from orchestrator.services.llm_router import LLMRouter
from orchestrator.services.reachy_client import ReachyClient
from orchestrator.services.conversation import ConversationManager
from orchestrator.services.persistence import PersistenceService
from orchestrator.services.prompt_loader import PromptLoader
from orchestrator.services.stt_service import STTService
from orchestrator.services.tts_service import TTSService
from orchestrator.services.vision_service import VisionService

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = app.state.settings
    app.state.start_time = time.time()

    # Initialize services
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

    # STT (downloads model on first run — can take a minute)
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

    logger.info(
        "reachy-orchestrator started",
        port=settings.port,
        agent_mock=settings.agent_mock,
        ollama_url=settings.ollama_url,
        text_model=settings.ollama_text_model,
        escalation_model=settings.ollama_escalation_model,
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

    cleanup_task.cancel()
    await app.state.persistence.shutdown()
    await app.state.llm_router.close()
    await app.state.reachy_client.close()
    logger.info("reachy-orchestrator shut down")


def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        settings = Settings()

    app = FastAPI(
        title="Reachy Orchestrator",
        version="0.1.0",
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

    # Serve web dashboard static files
    static_dir = Path(__file__).parent.parent.parent / "web" / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/")
        async def serve_dashboard():
            return FileResponse(str(static_dir / "index.html"))

    return app


app = create_app()
