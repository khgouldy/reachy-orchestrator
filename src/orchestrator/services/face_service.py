"""Face recognition service: detect, embed, and identify people.

Uses insightface for face detection and embedding extraction. Stores
known face embeddings in SQLite and matches against them using cosine
similarity.  When a known person is detected, their person-specific
memories can be loaded into conversation context.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import aiosqlite
import structlog

if TYPE_CHECKING:
    from orchestrator.services.reachy_client import ReachyClient

logger = structlog.get_logger()

_FACE_SCHEMA = """
CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    face_embedding BLOB NOT NULL,
    created_at REAL NOT NULL,
    last_seen REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_person_name ON persons(name);
"""

_MEMORY_PERSON_MIGRATION = """
ALTER TABLE memories ADD COLUMN person_id INTEGER REFERENCES persons(id);
"""


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


class FaceService:
    """Detects and identifies faces using insightface embeddings."""

    def __init__(
        self,
        db_path: str,
        reachy_client: ReachyClient | None = None,
        similarity_threshold: float = 0.6,
    ):
        self._db_path = Path(db_path)
        self._db: aiosqlite.Connection | None = None
        self.reachy = reachy_client
        self.similarity_threshold = similarity_threshold
        self._face_app = None  # insightface FaceAnalysis instance
        self._known_faces: list[dict] = []  # cached: [{id, name, embedding}]
        self._current_person: dict | None = None  # currently identified person

    @property
    def current_person(self) -> dict | None:
        """The most recently identified person, or None."""
        return self._current_person

    async def startup(self):
        """Initialize DB schema and load insightface model."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(str(self._db_path))
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(_FACE_SCHEMA)
        await self._db.commit()

        # Migrate memories table to add person_id if it doesn't have it
        await self._migrate_memories()

        # Load insightface model
        try:
            from insightface.app import FaceAnalysis
            self._face_app = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
            )
            self._face_app.prepare(ctx_id=0, det_size=(640, 640))
            logger.info("face_service_insightface_loaded")
        except ImportError:
            logger.warning(
                "face_service_insightface_not_available",
                detail="insightface not installed, face recognition will not work",
            )
        except Exception as e:
            logger.warning("face_service_model_load_error", error=str(e))

        # Load known faces from DB into cache
        await self._load_known_faces()
        logger.info(
            "face_service_started",
            db_path=str(self._db_path),
            known_faces=len(self._known_faces),
        )

    async def _migrate_memories(self):
        """Add person_id column to memories table if it doesn't exist."""
        if self._db is None:
            return
        try:
            cursor = await self._db.execute("PRAGMA table_info(memories)")
            columns = await cursor.fetchall()
            col_names = [c["name"] for c in columns]
            if "person_id" not in col_names:
                await self._db.execute(_MEMORY_PERSON_MIGRATION)
                await self._db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_mem_person ON memories(person_id)"
                )
                await self._db.commit()
                logger.info("face_service_migrated_memories_table")
        except Exception as e:
            # memories table might not exist yet (face service starts before memory)
            logger.debug("face_service_migration_skipped", reason=str(e))

    async def _load_known_faces(self):
        """Load all person embeddings from DB into memory cache."""
        if self._db is None:
            return
        cursor = await self._db.execute(
            "SELECT id, name, face_embedding FROM persons"
        )
        rows = await cursor.fetchall()
        self._known_faces = []
        for row in rows:
            embedding = np.frombuffer(row["face_embedding"], dtype=np.float32)
            self._known_faces.append({
                "id": row["id"],
                "name": row["name"],
                "embedding": embedding,
            })

    def extract_embedding(self, image_bytes: bytes) -> np.ndarray | None:
        """Extract face embedding from JPEG image bytes.

        Returns the embedding vector for the largest detected face,
        or None if no face is found.
        """
        if self._face_app is None:
            return None
        try:
            import cv2
            arr = np.frombuffer(image_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return None
            faces = self._face_app.get(img)
            if not faces:
                return None
            # Pick the largest face (by bounding box area)
            largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return largest.normed_embedding.astype(np.float32)
        except Exception as e:
            logger.error("face_embedding_extraction_error", error=str(e))
            return None

    def identify(self, embedding: np.ndarray) -> dict | None:
        """Match an embedding against known faces.

        Returns {"id": int, "name": str, "similarity": float} if a match
        is found above threshold, else None.
        """
        best_match = None
        best_sim = -1.0
        for known in self._known_faces:
            sim = _cosine_similarity(embedding, known["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_match = known
        if best_match and best_sim >= self.similarity_threshold:
            return {
                "id": best_match["id"],
                "name": best_match["name"],
                "similarity": round(best_sim, 4),
            }
        return None

    async def identify_from_frame(self, frame_bytes: bytes | None = None) -> dict:
        """Capture a frame (or use provided bytes) and identify who's in it.

        Returns:
            {"identified": True, "person": {...}, "embedding": None} on match
            {"identified": False, "person": None, "embedding": [...]} if unknown face
            {"identified": False, "person": None, "embedding": None} if no face
        """
        if frame_bytes is None and self.reachy:
            frame_bytes = await self.reachy.capture_frame()
        if not frame_bytes:
            self._current_person = None
            return {"identified": False, "person": None, "embedding": None}

        embedding = self.extract_embedding(frame_bytes)
        if embedding is None:
            self._current_person = None
            return {"identified": False, "person": None, "embedding": None}

        match = self.identify(embedding)
        if match:
            # Update last_seen
            await self._update_last_seen(match["id"])
            self._current_person = match
            return {"identified": True, "person": match, "embedding": None}

        self._current_person = None
        return {
            "identified": False,
            "person": None,
            "embedding": embedding.tolist(),
        }

    async def register_person(
        self,
        name: str,
        embedding: np.ndarray | None = None,
        frame_bytes: bytes | None = None,
    ) -> dict | None:
        """Register a new person with their face embedding.

        Either provide an embedding directly or frame_bytes to extract from.
        Returns the created person dict or None on failure.
        """
        if self._db is None:
            return None

        if embedding is None and frame_bytes is not None:
            embedding = self.extract_embedding(frame_bytes)
        if embedding is None and self.reachy:
            frame = await self.reachy.capture_frame()
            if frame:
                embedding = self.extract_embedding(frame)
        if embedding is None:
            return None

        # Ensure it's a numpy array
        if isinstance(embedding, list):
            embedding = np.array(embedding, dtype=np.float32)

        now = time.time()
        embedding_blob = embedding.astype(np.float32).tobytes()
        cursor = await self._db.execute(
            "INSERT INTO persons (name, face_embedding, created_at, last_seen) "
            "VALUES (?, ?, ?, ?)",
            (name, embedding_blob, now, now),
        )
        await self._db.commit()
        person_id = cursor.lastrowid

        # Update cache
        self._known_faces.append({
            "id": person_id,
            "name": name,
            "embedding": embedding,
        })

        logger.info("face_person_registered", name=name, person_id=person_id)
        return {"id": person_id, "name": name, "created_at": now}

    async def list_people(self) -> list[dict]:
        """Return all registered people."""
        if self._db is None:
            return []
        cursor = await self._db.execute(
            "SELECT id, name, created_at, last_seen FROM persons ORDER BY name"
        )
        rows = await cursor.fetchall()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "created_at": row["created_at"],
                "last_seen": row["last_seen"],
            }
            for row in rows
        ]

    async def get_person(self, person_id: int) -> dict | None:
        """Get a single person by ID."""
        if self._db is None:
            return None
        cursor = await self._db.execute(
            "SELECT id, name, created_at, last_seen FROM persons WHERE id = ?",
            (person_id,),
        )
        row = await cursor.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "last_seen": row["last_seen"],
        }

    async def delete_person(self, person_id: int) -> bool:
        """Delete a person and remove from cache. Returns True if deleted."""
        if self._db is None:
            return False
        cursor = await self._db.execute(
            "DELETE FROM persons WHERE id = ?", (person_id,)
        )
        await self._db.commit()
        if cursor.rowcount == 0:
            return False
        # Remove from cache
        self._known_faces = [f for f in self._known_faces if f["id"] != person_id]
        # Unlink memories (set person_id to NULL, don't delete them)
        try:
            await self._db.execute(
                "UPDATE memories SET person_id = NULL WHERE person_id = ?",
                (person_id,),
            )
            await self._db.commit()
        except Exception:
            pass  # memories table might not have person_id yet
        logger.info("face_person_deleted", person_id=person_id)
        return True

    async def _update_last_seen(self, person_id: int):
        """Update the last_seen timestamp for a person."""
        if self._db is None:
            return
        await self._db.execute(
            "UPDATE persons SET last_seen = ? WHERE id = ?",
            (time.time(), person_id),
        )
        await self._db.commit()

    async def get_person_memories(self, person_id: int) -> list[dict]:
        """Retrieve memories associated with a specific person."""
        if self._db is None:
            return []
        try:
            cursor = await self._db.execute(
                "SELECT fact, category, importance FROM memories "
                "WHERE person_id = ? ORDER BY importance DESC, last_accessed DESC LIMIT 20",
                (person_id,),
            )
            rows = await cursor.fetchall()
            return [
                {"fact": r["fact"], "category": r["category"], "importance": r["importance"]}
                for r in rows
            ]
        except Exception:
            return []

    async def format_person_context(self) -> str:
        """If a person is currently identified, format their memories for the prompt."""
        if not self._current_person:
            return ""
        person_id = self._current_person["id"]
        name = self._current_person["name"]
        memories = await self.get_person_memories(person_id)
        if not memories:
            return f"You are currently talking to {name}."
        lines = [f"- [{m['category']}] {m['fact']}" for m in memories]
        return (
            f"You are currently talking to {name}. "
            f"Things you remember about {name}:\n" + "\n".join(lines)
        )

    async def shutdown(self):
        """Close the database connection."""
        if self._db:
            await self._db.close()
            self._db = None
            logger.info("face_service_shutdown")
