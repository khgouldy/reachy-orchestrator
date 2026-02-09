"""Persistent cross-session memory: extract, store, and recall facts.

The memory system extracts key facts from conversations (names, preferences,
topics discussed) and stores them in SQLite.  Relevant memories are retrieved
by keyword overlap and recency, then injected into the system prompt so the
robot *knows* the user across sessions.
"""

from __future__ import annotations

import time
from pathlib import Path

import aiosqlite
import structlog

logger = structlog.get_logger()

_MEMORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    source_conversation TEXT,
    importance INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    last_accessed REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_category ON memories(category);
CREATE INDEX IF NOT EXISTS idx_mem_importance ON memories(importance DESC);
"""

# Prompt used to extract facts from a conversation exchange
EXTRACTION_PROMPT = """\
You are a memory extraction system. Given this conversation exchange, extract \
any important facts worth remembering for future conversations. Focus on:
- Names of people, pets, places
- Personal preferences, hobbies, interests
- Projects or goals mentioned
- Technical skills or tools used
- Important dates or events

Return ONLY a JSON array of objects, each with "fact" (string) and "category" \
(one of: personal, preference, project, skill, event, general). If nothing \
worth remembering, return an empty array [].

Exchange:
User: {user_message}
Assistant: {assistant_message}

JSON array:"""


class MemoryService:
    """Extracts and retrieves conversational memories."""

    def __init__(self, db_path: str, max_context_memories: int = 10):
        self._db_path = Path(db_path)
        self._db: aiosqlite.Connection | None = None
        self.max_context_memories = max_context_memories

    async def startup(self):
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(str(self._db_path))
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(_MEMORY_SCHEMA)
        await self._db.commit()
        logger.info("memory_service_started", db_path=str(self._db_path))

    async def shutdown(self):
        if self._db:
            await self._db.close()
            self._db = None

    async def store(
        self,
        fact: str,
        category: str = "general",
        source_conversation: str | None = None,
        importance: int = 1,
        person_id: int | None = None,
    ):
        """Store a single memory fact, optionally linked to a person."""
        if self._db is None:
            return
        # Avoid duplicates (exact match)
        cursor = await self._db.execute(
            "SELECT id FROM memories WHERE fact = ?", (fact,)
        )
        if await cursor.fetchone():
            # Update last_accessed instead
            await self._db.execute(
                "UPDATE memories SET last_accessed = ? WHERE fact = ?",
                (time.time(), fact),
            )
            await self._db.commit()
            return

        now = time.time()
        # Use person_id column if available (added by face service migration)
        try:
            await self._db.execute(
                "INSERT INTO memories (fact, category, source_conversation, importance, "
                "created_at, last_accessed, person_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (fact, category, source_conversation, importance, now, now, person_id),
            )
        except Exception:
            # Fallback if person_id column doesn't exist yet
            await self._db.execute(
                "INSERT INTO memories (fact, category, source_conversation, importance, "
                "created_at, last_accessed) VALUES (?, ?, ?, ?, ?, ?)",
                (fact, category, source_conversation, importance, now, now),
            )
        await self._db.commit()
        logger.info("memory_stored", fact=fact[:60], category=category, person_id=person_id)

    async def recall(
        self,
        query: str = "",
        limit: int | None = None,
    ) -> list[dict]:
        """Retrieve relevant memories, ranked by importance and recency.

        If *query* is provided, boost memories whose text overlaps with query
        keywords.  Otherwise return the most important / recent memories.
        """
        if self._db is None:
            return []
        limit = limit or self.max_context_memories

        # Fetch more candidates than we need, then rank in Python
        cursor = await self._db.execute(
            "SELECT id, fact, category, importance, created_at, last_accessed "
            "FROM memories ORDER BY importance DESC, last_accessed DESC LIMIT ?",
            (limit * 3,),
        )
        rows = await cursor.fetchall()
        if not rows:
            return []

        query_words = set(query.lower().split()) if query else set()

        def _score(row):
            # Base score from importance (0-5) and recency
            age_hours = (time.time() - row["last_accessed"]) / 3600
            recency_bonus = max(0, 10 - age_hours)  # higher if recent
            keyword_bonus = 0
            if query_words:
                fact_words = set(row["fact"].lower().split())
                keyword_bonus = len(query_words & fact_words) * 5
            return row["importance"] * 3 + recency_bonus + keyword_bonus

        scored = sorted(rows, key=_score, reverse=True)[:limit]

        # Update last_accessed for returned memories
        ids = [r["id"] for r in scored]
        if ids:
            placeholders = ",".join("?" * len(ids))
            await self._db.execute(
                f"UPDATE memories SET last_accessed = ? WHERE id IN ({placeholders})",
                [time.time()] + ids,
            )
            await self._db.commit()

        return [
            {"fact": r["fact"], "category": r["category"], "importance": r["importance"]}
            for r in scored
        ]

    async def format_context(self, query: str = "") -> str:
        """Return a formatted string of relevant memories for injection into
        the system prompt."""
        memories = await self.recall(query)
        if not memories:
            return ""
        lines = [f"- [{m['category']}] {m['fact']}" for m in memories]
        return "Things you remember about this user:\n" + "\n".join(lines)

    async def count(self) -> int:
        if self._db is None:
            return 0
        cursor = await self._db.execute("SELECT COUNT(*) FROM memories")
        row = await cursor.fetchone()
        return row[0] if row else 0

    async def clear(self):
        """Delete all memories (for testing/reset)."""
        if self._db is None:
            return
        await self._db.execute("DELETE FROM memories")
        await self._db.commit()
