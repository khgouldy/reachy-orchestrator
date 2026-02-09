from pydantic import BaseModel
from typing import Optional
from enum import Enum
from datetime import datetime


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ConversationRequest(BaseModel):
    text: str
    include_vision: bool = False
    conversation_id: Optional[str] = None
    mode: str = "conversational"


class ConversationResponse(BaseModel):
    text: str
    audio_base64: Optional[str] = None
    expression: Optional[str] = None
    actions_taken: list[str] = []
    model_used: str
    conversation_id: str
    latency_ms: float


class VisionRequest(BaseModel):
    prompt: str = "What do you see in this image?"
    frame_base64: Optional[str] = None  # If None, capture from agent


class VisionResponse(BaseModel):
    description: str
    model_used: str
    latency_ms: float


class VisionReadRequest(BaseModel):
    """OCR / document reading request."""
    prompt: str = "Read all text visible in this image. Then summarize what the document is about."
    frame_base64: Optional[str] = None
    conversation_id: Optional[str] = None  # For follow-up questions about the document


class VisionReadResponse(BaseModel):
    text_content: str
    summary: str
    model_used: str
    latency_ms: float
    conversation_id: str


class TranscribeRequest(BaseModel):
    audio_base64: str  # base64-encoded WAV or raw PCM
    sample_rate: int = 16000


class TranscribeResponse(BaseModel):
    text: str
    latency_ms: float


class AudioConversationRequest(BaseModel):
    audio_base64: str  # base64 WAV from microphone
    sample_rate: int = 16000
    include_vision: bool = False
    conversation_id: Optional[str] = None
    mode: str = "conversational"


class HealthResponse(BaseModel):
    status: str
    agent_connected: bool
    ollama_connected: bool
    stt_available: bool
    tts_available: bool
    vision_available: bool
    memory_count: int
    awareness_active: bool
    behavior_state: str
    models_available: list[str]
    available_modes: list[str]
    uptime_seconds: float


class MemoryRequest(BaseModel):
    fact: str
    category: str = "general"


class MemoryResponse(BaseModel):
    memories: list[dict]
    total_count: int


class BehaviorStateResponse(BaseModel):
    state: str
    enabled: bool
    awareness_enabled: bool
    person_detected: bool
    latest_scene: Optional[str] = None
