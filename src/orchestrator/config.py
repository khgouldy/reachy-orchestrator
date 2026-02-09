from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
    # Server
    host: str = "0.0.0.0"
    port: int = 8200
    log_level: str = "INFO"

    # CORS
    cors_origins: list[str] = ["http://localhost:8200", "http://localhost:3000"]

    # Pi Agent connection
    agent_url: str = "http://localhost:8100"
    agent_mock: bool = True  # Use mock agent (no Pi needed)

    # Ollama
    ollama_url: str = "http://localhost:11434"
    ollama_text_model: str = "qwen3:8b"
    ollama_vision_model: str = "kimi-vl-a3b-thinking"
    ollama_escalation_model: str = "deepseek-r1:14b"  # Complex reasoning

    # STT
    stt_backend: Literal["faster-whisper", "none"] = "faster-whisper"
    stt_model: str = "large-v3-turbo"

    # TTS
    tts_backend: Literal["piper", "none"] = "piper"
    tts_voice: str = "en_US-lessac-medium"
    tts_speed: float = 1.0

    # Persistence
    db_path: str = "data/conversations.db"

    # Conversation
    conversation_timeout: float = 60.0
    max_context_messages: int = 20
    default_prompt_mode: str = "conversational"

    # LLM routing
    complexity_threshold: float = 0.7

    # Memory
    memory_enabled: bool = True
    memory_max_context: int = 10

    # Vision awareness
    awareness_enabled: bool = True
    awareness_interval: float = 10.0  # seconds between captures
    awareness_buffer_size: int = 6

    # Behavior engine
    behavior_enabled: bool = True
    behavior_idle_timeout: float = 30.0
    behavior_curiosity_interval: float = 45.0

    # Tool calling
    tool_calling_enabled: bool = True

    # Alerts
    alerts_enabled: bool = True
    alerts_cooldown: float = 300.0  # Default seconds between re-triggers
    alerts_notify_urls: list[str] = []  # Default Apprise URLs (all rules)
    alerts_rules_path: str = "config/alerts.yaml"

    # Narrator (proactive scene narration)
    narrator_enabled: bool = False
    narrator_cooldown_seconds: int = 30
    narrator_significance_threshold: str = "medium"  # low / medium / high

    # Visual object tracker (head following)
    tracking_enabled: bool = False
    tracking_fps: int = 5
    tracking_pid_kp: float = 0.03
    tracking_pid_ki: float = 0.001
    tracking_pid_kd: float = 0.01

    # Sound localization
    sound_localization_enabled: bool = False
    sound_localization_threshold: float = 3.0  # Multiplier above noise floor
    sound_localization_sweep_positions: int = 5

    # Face recognition
    face_recognition_enabled: bool = False
    face_similarity_threshold: float = 0.6

    model_config = {"env_prefix": "ORCH_", "env_file": ".env"}
