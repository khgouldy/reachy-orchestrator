"""SQLite persistence for conversation history via aiosqlite."""

import time
from pathlib import Path

import aiosqlite
import structlog

logger = structlog.get_logger()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    model_used TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_id ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_created_at ON messages(created_at);
"""


class PersistenceService:
    def __init__(self, db_path: str):
        self._db_path = Path(db_path)
        self._db: aiosqlite.Connection | None = None

    async def startup(self):
        """Create DB directory, open connection, and ensure schema exists."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(str(self._db_path))
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(_SCHEMA)
        await self._db.commit()
        logger.info("persistence_started", db_path=str(self._db_path))

    async def shutdown(self):
        """Close the database connection."""
        if self._db is not None:
            await self._db.close()
            self._db = None
            logger.info("persistence_shutdown")

    async def save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        model_used: str | None = None,
    ):
        """Persist a single message row."""
        if self._db is None:
            return
        try:
            await self._db.execute(
                "INSERT INTO messages (conversation_id, role, content, model_used, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (conversation_id, role, content, model_used, time.time()),
            )
            await self._db.commit()
        except Exception:
            logger.exception("persistence_save_error", conversation_id=conversation_id)

    async def get_history(self, conversation_id: str, limit: int = 20) -> list[dict]:
        """Return the most recent *limit* messages for a conversation in chronological order."""
        if self._db is None:
            return []
        cursor = await self._db.execute(
            "SELECT role, content, model_used, created_at "
            "FROM messages WHERE conversation_id = ? "
            "ORDER BY created_at DESC LIMIT ?",
            (conversation_id, limit),
        )
        rows = await cursor.fetchall()
        # Reverse so oldest first (chronological)
        return [
            {
                "role": row["role"],
                "content": row["content"],
                "model_used": row["model_used"],
                "created_at": row["created_at"],
            }
            for row in reversed(rows)
        ]

    async def list_conversations(self, limit: int = 50) -> list[dict]:
        """Return summaries of recent conversations (id, message_count, last_activity)."""
        if self._db is None:
            return []
        cursor = await self._db.execute(
            "SELECT conversation_id, COUNT(*) AS message_count, MAX(created_at) AS last_activity "
            "FROM messages "
            "GROUP BY conversation_id "
            "ORDER BY last_activity DESC "
            "LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {
                "conversation_id": row["conversation_id"],
                "message_count": row["message_count"],
                "last_activity": row["last_activity"],
            }
            for row in rows
        ]
