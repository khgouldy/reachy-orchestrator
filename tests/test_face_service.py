"""Tests for the face recognition service and API endpoints.

All face embedding extraction is mocked — no insightface model required.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from httpx import AsyncClient, ASGITransport

from orchestrator.config import Settings
from orchestrator.main import create_app
from orchestrator.services.face_service import FaceService, _cosine_similarity
from tests.conftest import _setup_app_state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_embedding(seed: int = 42) -> np.ndarray:
    """Generate a deterministic 512-dim face embedding."""
    rng = np.random.RandomState(seed)
    vec = rng.randn(512).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _similar_embedding(base: np.ndarray, noise: float = 0.05) -> np.ndarray:
    """Create an embedding similar to `base` with small perturbation."""
    rng = np.random.RandomState(99)
    perturbed = base + rng.randn(*base.shape).astype(np.float32) * noise
    return perturbed / np.linalg.norm(perturbed)


def _different_embedding() -> np.ndarray:
    """Create a very different embedding."""
    return _random_embedding(seed=12345)


# ---------------------------------------------------------------------------
# 1. Cosine similarity utility
# ---------------------------------------------------------------------------

class TestCosineSimilarity:
    def test_identical_vectors(self):
        a = _random_embedding()
        assert _cosine_similarity(a, a) == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert _cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-5)

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([-1.0, 0.0], dtype=np.float32)
        assert _cosine_similarity(a, b) == pytest.approx(-1.0, abs=1e-5)

    def test_zero_vector(self):
        a = np.zeros(10, dtype=np.float32)
        b = _random_embedding()[:10]
        assert _cosine_similarity(a, b) == 0.0

    def test_similar_vectors_high_score(self):
        base = _random_embedding()
        similar = _similar_embedding(base, noise=0.01)
        sim = _cosine_similarity(base, similar)
        assert sim > 0.9


# ---------------------------------------------------------------------------
# 2. FaceService unit tests (with SQLite, mocked insightface)
# ---------------------------------------------------------------------------

class TestFaceServiceUnit:
    """Unit tests for FaceService using a temp in-memory DB."""

    @pytest.fixture()
    async def face_svc(self, tmp_path):
        """Create a FaceService with temp SQLite and no insightface."""
        db_path = str(tmp_path / "test.db")
        svc = FaceService(
            db_path=db_path,
            similarity_threshold=0.6,
        )
        # Bypass insightface loading - directly set _face_app to None
        await svc.startup()
        svc._face_app = None  # ensure no actual model
        yield svc
        await svc.shutdown()

    async def test_register_person_with_embedding(self, face_svc: FaceService):
        """Register a person with a provided embedding."""
        emb = _random_embedding(seed=1)
        result = await face_svc.register_person(name="Alice", embedding=emb)
        assert result is not None
        assert result["name"] == "Alice"
        assert result["id"] == 1

    async def test_register_person_adds_to_cache(self, face_svc: FaceService):
        """Registered person should appear in the known faces cache."""
        emb = _random_embedding(seed=2)
        await face_svc.register_person(name="Bob", embedding=emb)
        assert len(face_svc._known_faces) == 1
        assert face_svc._known_faces[0]["name"] == "Bob"

    async def test_register_returns_none_without_embedding(self, face_svc: FaceService):
        """Registration fails if no embedding can be extracted."""
        result = await face_svc.register_person(name="NoFace")
        assert result is None

    async def test_identify_match(self, face_svc: FaceService):
        """Identification returns the correct person for a matching embedding."""
        emb = _random_embedding(seed=3)
        await face_svc.register_person(name="Charlie", embedding=emb)

        similar = _similar_embedding(emb, noise=0.05)
        match = face_svc.identify(similar)
        assert match is not None
        assert match["name"] == "Charlie"
        assert match["similarity"] >= 0.6

    async def test_identify_no_match(self, face_svc: FaceService):
        """Identification returns None for a non-matching embedding."""
        emb = _random_embedding(seed=4)
        await face_svc.register_person(name="Dave", embedding=emb)

        different = _different_embedding()
        match = face_svc.identify(different)
        assert match is None

    async def test_identify_best_match_among_multiple(self, face_svc: FaceService):
        """When multiple people are registered, the best match is returned."""
        emb_a = _random_embedding(seed=10)
        emb_b = _random_embedding(seed=20)
        await face_svc.register_person(name="Alice", embedding=emb_a)
        await face_svc.register_person(name="Bob", embedding=emb_b)

        # Query with something similar to Alice
        query = _similar_embedding(emb_a, noise=0.03)
        match = face_svc.identify(query)
        assert match is not None
        assert match["name"] == "Alice"

    async def test_list_people(self, face_svc: FaceService):
        """List all registered people."""
        await face_svc.register_person(name="Alice", embedding=_random_embedding(1))
        await face_svc.register_person(name="Bob", embedding=_random_embedding(2))
        people = await face_svc.list_people()
        assert len(people) == 2
        names = {p["name"] for p in people}
        assert names == {"Alice", "Bob"}

    async def test_get_person(self, face_svc: FaceService):
        """Get a specific person by ID."""
        result = await face_svc.register_person(name="Eve", embedding=_random_embedding(5))
        person = await face_svc.get_person(result["id"])
        assert person is not None
        assert person["name"] == "Eve"

    async def test_get_person_not_found(self, face_svc: FaceService):
        """Get returns None for non-existent person."""
        person = await face_svc.get_person(999)
        assert person is None

    async def test_delete_person(self, face_svc: FaceService):
        """Delete a person removes them from DB and cache."""
        result = await face_svc.register_person(name="Frank", embedding=_random_embedding(6))
        pid = result["id"]

        deleted = await face_svc.delete_person(pid)
        assert deleted is True
        assert len(face_svc._known_faces) == 0

        person = await face_svc.get_person(pid)
        assert person is None

    async def test_delete_person_not_found(self, face_svc: FaceService):
        """Delete returns False for non-existent person."""
        deleted = await face_svc.delete_person(999)
        assert deleted is False

    async def test_identify_from_frame_no_frame(self, face_svc: FaceService):
        """identify_from_frame with no frame and no reachy returns no face."""
        result = await face_svc.identify_from_frame(frame_bytes=None)
        assert result["identified"] is False
        assert result["person"] is None
        assert result["embedding"] is None

    async def test_current_person_updates(self, face_svc: FaceService):
        """current_person is updated after identification."""
        emb = _random_embedding(seed=7)
        await face_svc.register_person(name="Grace", embedding=emb)

        # Mock extract_embedding to return a similar vector
        similar = _similar_embedding(emb, noise=0.03)
        face_svc.extract_embedding = MagicMock(return_value=similar)

        result = await face_svc.identify_from_frame(frame_bytes=b"fake_jpeg")
        assert result["identified"] is True
        assert face_svc.current_person is not None
        assert face_svc.current_person["name"] == "Grace"

    async def test_current_person_none_on_no_match(self, face_svc: FaceService):
        """current_person is None when no match found."""
        emb = _random_embedding(seed=8)
        await face_svc.register_person(name="Heidi", embedding=emb)

        face_svc.extract_embedding = MagicMock(return_value=_different_embedding())
        result = await face_svc.identify_from_frame(frame_bytes=b"fake_jpeg")
        assert result["identified"] is False
        assert face_svc.current_person is None

    async def test_format_person_context_no_person(self, face_svc: FaceService):
        """format_person_context returns empty string when no person identified."""
        context = await face_svc.format_person_context()
        assert context == ""

    async def test_format_person_context_with_person(self, face_svc: FaceService):
        """format_person_context returns person info when someone is identified."""
        emb = _random_embedding(seed=9)
        await face_svc.register_person(name="Ivy", embedding=emb)

        # Set current person manually
        face_svc._current_person = {"id": 1, "name": "Ivy", "similarity": 0.95}

        context = await face_svc.format_person_context()
        assert "Ivy" in context

    async def test_register_with_list_embedding(self, face_svc: FaceService):
        """Registration accepts list as embedding (e.g., from JSON)."""
        emb_list = _random_embedding(seed=11).tolist()
        result = await face_svc.register_person(name="Jack", embedding=emb_list)
        assert result is not None
        assert result["name"] == "Jack"
        # Should be stored as numpy in cache
        assert isinstance(face_svc._known_faces[0]["embedding"], np.ndarray)

    async def test_last_seen_updates_on_identify(self, face_svc: FaceService):
        """last_seen timestamp updates when a person is identified."""
        emb = _random_embedding(seed=12)
        result = await face_svc.register_person(name="Kate", embedding=emb)
        pid = result["id"]

        before = (await face_svc.get_person(pid))["last_seen"]

        # Small delay to ensure timestamp differs
        import asyncio
        await asyncio.sleep(0.01)

        similar = _similar_embedding(emb, noise=0.03)
        face_svc.extract_embedding = MagicMock(return_value=similar)
        await face_svc.identify_from_frame(frame_bytes=b"fake")

        after = (await face_svc.get_person(pid))["last_seen"]
        assert after >= before


# ---------------------------------------------------------------------------
# 3. Memory integration tests
# ---------------------------------------------------------------------------

class TestFaceMemoryIntegration:
    """Test that the memory service correctly handles person_id."""

    @pytest.fixture()
    async def services(self, tmp_path):
        """Create face + memory services sharing the same DB."""
        from orchestrator.services.memory_service import MemoryService

        db_path = str(tmp_path / "integrated.db")

        # Memory first (creates memories table)
        memory = MemoryService(db_path=db_path, max_context_memories=10)
        await memory.startup()

        # Face service (adds person_id column via migration)
        face = FaceService(db_path=db_path, similarity_threshold=0.6)
        await face.startup()
        face._face_app = None

        yield memory, face

        await face.shutdown()
        await memory.shutdown()

    async def test_store_memory_with_person_id(self, services):
        """Memory can be stored with a person_id."""
        memory, face = services

        # Register a person
        emb = _random_embedding(seed=50)
        person = await face.register_person(name="TestUser", embedding=emb)

        # Store a memory tagged to this person
        await memory.store("Likes pizza", "preference", person_id=person["id"])

        # Retrieve person-specific memories
        memories = await face.get_person_memories(person["id"])
        assert len(memories) == 1
        assert memories[0]["fact"] == "Likes pizza"

    async def test_store_memory_without_person_id(self, services):
        """Memory without person_id still works (backward compat)."""
        memory, face = services
        await memory.store("General fact", "general")

        # Should not appear in person-specific queries
        memories = await face.get_person_memories(999)
        assert len(memories) == 0

    async def test_delete_person_unlinks_memories(self, services):
        """Deleting a person sets their memories' person_id to NULL."""
        memory, face = services

        emb = _random_embedding(seed=51)
        person = await face.register_person(name="ToDelete", embedding=emb)
        pid = person["id"]

        await memory.store("Important fact", "personal", person_id=pid)
        assert len(await face.get_person_memories(pid)) == 1

        await face.delete_person(pid)

        # Memory still exists but not linked to the person
        memories = await face.get_person_memories(pid)
        assert len(memories) == 0

        # Memory count should still include it
        count = await memory.count()
        assert count == 1


# ---------------------------------------------------------------------------
# 4. Tool executor integration
# ---------------------------------------------------------------------------

class TestToolExecutorFaceIntegration:
    """Test that the remember tool auto-tags with person_id."""

    @pytest.fixture()
    async def tool_exec(self, tmp_path):
        """Create a ToolExecutor with real memory + face services."""
        from orchestrator.services.memory_service import MemoryService
        from orchestrator.services.tool_executor import ToolExecutor
        from orchestrator.services.reachy_client import ReachyClient

        db_path = str(tmp_path / "tools.db")

        memory = MemoryService(db_path=db_path, max_context_memories=10)
        await memory.startup()

        face = FaceService(db_path=db_path, similarity_threshold=0.6)
        await face.startup()
        face._face_app = None

        reachy = ReachyClient(base_url="http://localhost:8100", mock=True)

        executor = ToolExecutor(
            reachy_client=reachy,
            memory_service=memory,
            face_service=face,
        )

        yield executor, memory, face

        await face.shutdown()
        await memory.shutdown()
        await reachy.close()

    async def test_remember_tags_with_person(self, tool_exec):
        """When face ID is active, remember tool tags the memory with person_id."""
        executor, memory, face = tool_exec

        # Register and "identify" a person
        emb = _random_embedding(seed=60)
        person = await face.register_person(name="Kevin", embedding=emb)
        face._current_person = {"id": person["id"], "name": "Kevin", "similarity": 0.95}

        result = await executor.execute("remember", {"fact": "Likes Python", "category": "skill"})
        assert "Kevin" in result

        # Check memory was tagged
        memories = await face.get_person_memories(person["id"])
        assert len(memories) == 1
        assert memories[0]["fact"] == "Likes Python"

    async def test_remember_without_face(self, tool_exec):
        """Without face ID, remember works normally without person_id."""
        executor, memory, face = tool_exec

        result = await executor.execute("remember", {"fact": "General info", "category": "general"})
        assert "Remembered:" in result

        count = await memory.count()
        assert count == 1


# ---------------------------------------------------------------------------
# 5. API endpoint tests
# ---------------------------------------------------------------------------

class TestFaceAPIEndpoints:
    """Test the /faces/* REST API endpoints."""

    def _make_settings(self):
        return Settings(
            stt_backend="none",
            tts_backend="none",
            agent_mock=True,
            memory_enabled=False,
            awareness_enabled=False,
            behavior_enabled=False,
            tool_calling_enabled=False,
            alerts_enabled=False,
            narrator_enabled=False,
            face_recognition_enabled=False,
        )

    async def test_face_endpoints_503_when_disabled(self):
        """All face endpoints return 503 when face recognition is disabled."""
        settings = self._make_settings()
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b"],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.post("/faces/register", json={"name": "Test"})
                assert resp.status_code == 503

                resp = await ac.get("/faces/identify")
                assert resp.status_code == 503

                resp = await ac.get("/faces/people")
                assert resp.status_code == 503

                resp = await ac.delete("/faces/people/1")
                assert resp.status_code == 503

    async def test_face_register_endpoint(self, tmp_path):
        """POST /faces/register creates a person when face service is active."""
        settings = self._make_settings()
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b"],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)

            # Set up a real face service (mocked insightface)
            face_svc = FaceService(
                db_path=str(tmp_path / "api_test.db"),
                similarity_threshold=0.6,
            )
            await face_svc.startup()
            face_svc._face_app = None

            # Mock extract_embedding for the register call
            emb = _random_embedding(seed=70)
            face_svc.extract_embedding = MagicMock(return_value=emb)
            app.state.face_service = face_svc

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                import base64
                fake_frame = base64.b64encode(b"\xff\xd8\xff\xe0fake").decode()
                resp = await ac.post(
                    "/faces/register",
                    json={"name": "TestPerson", "frame_base64": fake_frame},
                )
                assert resp.status_code == 201
                body = resp.json()
                assert body["name"] == "TestPerson"
                assert "id" in body

            await face_svc.shutdown()

    async def test_face_list_people_endpoint(self, tmp_path):
        """GET /faces/people returns registered people."""
        settings = self._make_settings()
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b"],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)

            face_svc = FaceService(
                db_path=str(tmp_path / "list_test.db"),
                similarity_threshold=0.6,
            )
            await face_svc.startup()
            face_svc._face_app = None

            # Register two people directly
            await face_svc.register_person(name="Alice", embedding=_random_embedding(1))
            await face_svc.register_person(name="Bob", embedding=_random_embedding(2))
            app.state.face_service = face_svc

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get("/faces/people")
                assert resp.status_code == 200
                people = resp.json()
                assert len(people) == 2

            await face_svc.shutdown()

    async def test_face_delete_endpoint(self, tmp_path):
        """DELETE /faces/people/{id} removes a person."""
        settings = self._make_settings()
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b"],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)

            face_svc = FaceService(
                db_path=str(tmp_path / "delete_test.db"),
                similarity_threshold=0.6,
            )
            await face_svc.startup()
            face_svc._face_app = None

            result = await face_svc.register_person(
                name="ToDelete", embedding=_random_embedding(3)
            )
            app.state.face_service = face_svc

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.delete(f"/faces/people/{result['id']}")
                assert resp.status_code == 200
                assert resp.json()["deleted"] == result["id"]

                # Delete again should 404
                resp = await ac.delete(f"/faces/people/{result['id']}")
                assert resp.status_code == 404

            await face_svc.shutdown()

    async def test_face_identify_endpoint_no_face(self, tmp_path):
        """GET /faces/identify returns not identified when no face is found."""
        settings = self._make_settings()
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b"],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)

            face_svc = FaceService(
                db_path=str(tmp_path / "identify_test.db"),
                similarity_threshold=0.6,
            )
            await face_svc.startup()
            face_svc._face_app = None
            # extract_embedding returns None (no face in frame)
            face_svc.extract_embedding = MagicMock(return_value=None)
            app.state.face_service = face_svc

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get("/faces/identify")
                assert resp.status_code == 200
                body = resp.json()
                assert body["identified"] is False
                assert body["has_face"] is False

            await face_svc.shutdown()

    async def test_face_identify_endpoint_match(self, tmp_path):
        """GET /faces/identify returns the matched person."""
        settings = self._make_settings()
        with (
            patch(
                "orchestrator.services.ollama_client.OllamaClient.is_available",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.list_models",
                new_callable=AsyncMock,
                return_value=["qwen3:8b"],
            ),
            patch(
                "orchestrator.services.ollama_client.OllamaClient.chat",
                new_callable=AsyncMock,
            ),
        ):
            app = create_app(settings)
            _setup_app_state(app, settings)

            face_svc = FaceService(
                db_path=str(tmp_path / "identify_match.db"),
                reachy_client=app.state.reachy_client,
                similarity_threshold=0.6,
            )
            await face_svc.startup()
            face_svc._face_app = None

            emb = _random_embedding(seed=80)
            await face_svc.register_person(name="MatchMe", embedding=emb)

            # Mock extract to return a similar embedding
            similar = _similar_embedding(emb, noise=0.03)
            face_svc.extract_embedding = MagicMock(return_value=similar)
            app.state.face_service = face_svc

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                resp = await ac.get("/faces/identify")
                assert resp.status_code == 200
                body = resp.json()
                assert body["identified"] is True
                assert body["person"]["name"] == "MatchMe"
                assert body["has_face"] is True

            await face_svc.shutdown()
