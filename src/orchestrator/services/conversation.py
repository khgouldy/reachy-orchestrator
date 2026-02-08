"""Session-based conversation context manager with optional SQLite persistence."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from orchestrator.services.persistence import PersistenceService

logger = structlog.get_logger()


@dataclass
class Conversation:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    messages: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        self.last_activity = time.time()

    def get_context(self, max_messages: int = 20) -> list[dict]:
        return self.messages[-max_messages:]

    def is_expired(self, timeout: float = 60.0) -> bool:
        return (time.time() - self.last_activity) > timeout


class ConversationManager:
    def __init__(
        self,
        timeout: float = 60.0,
        max_messages: int = 20,
        persistence: PersistenceService | None = None,
    ):
        self._conversations: dict[str, Conversation] = {}
        self.timeout = timeout
        self.max_messages = max_messages
        self._persistence = persistence

    def get_or_create(self, conversation_id: str | None = None) -> Conversation:
        """Sync version -- uses in-memory cache only (no DB restore).

        Prefer async_get_or_create from async handlers so expired/restarted
        conversations can be restored from SQLite.
        """
        if conversation_id and conversation_id in self._conversations:
            conv = self._conversations[conversation_id]
            if not conv.is_expired(self.timeout):
                return conv

        conv = Conversation()
        self._conversations[conv.id] = conv
        return conv

    async def async_get_or_create(self, conversation_id: str | None = None) -> Conversation:
        """Async version of get_or_create that can restore from persistence."""
        if conversation_id and conversation_id in self._conversations:
            conv = self._conversations[conversation_id]
            if not conv.is_expired(self.timeout):
                return conv

        # If an ID was provided but not in memory, try restoring from persistence
        if conversation_id and self._persistence is not None:
            conv = await self._restore_from_db(conversation_id)
            if conv is not None:
                self._conversations[conv.id] = conv
                return conv

        conv = Conversation()
        self._conversations[conv.id] = conv
        return conv

    async def _restore_from_db(self, conversation_id: str) -> Conversation | None:
        """Load a conversation from SQLite persistence."""
        if self._persistence is None:
            return None
        try:
            rows = await self._persistence.get_history(
                conversation_id, limit=self.max_messages
            )
            if not rows:
                return None
            conv = Conversation(id=conversation_id)
            for row in rows:
                conv.messages.append({"role": row["role"], "content": row["content"]})
            conv.last_activity = time.time()
            logger.info("conversation_restored", conversation_id=conversation_id, messages=len(rows))
            return conv
        except Exception:
            logger.exception("conversation_restore_error", conversation_id=conversation_id)
            return None

    def persist_message(
        self, conversation_id: str, role: str, content: str, model_used: str | None = None
    ):
        """Fire-and-forget save to SQLite (non-blocking)."""
        if self._persistence is None:
            return
        try:
            asyncio.create_task(
                self._persistence.save_message(conversation_id, role, content, model_used)
            )
        except RuntimeError:
            # No running event loop (e.g. during tests)
            pass

    def cleanup(self) -> int:
        """Remove expired sessions. Returns number purged."""
        expired = [k for k, v in self._conversations.items() if v.is_expired(self.timeout)]
        for k in expired:
            del self._conversations[k]
        return len(expired)
