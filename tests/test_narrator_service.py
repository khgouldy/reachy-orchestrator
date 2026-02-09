"""Tests for the proactive scene narrator service."""

import time

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from orchestrator.services.narrator_service import NarratorService, Narration
from orchestrator.services.behavior_engine import BehaviorState


@pytest.fixture()
def mock_ollama():
    ollama = AsyncMock()
    ollama.chat = AsyncMock(return_value="NONE")
    return ollama


@pytest.fixture()
def mock_tts():
    tts = AsyncMock()
    tts.synthesize_base64 = AsyncMock(return_value=("base64audio", 22050))
    tts.is_available = True
    return tts


@pytest.fixture()
def mock_reachy():
    reachy = AsyncMock()
    reachy.speak = AsyncMock()
    return reachy


@pytest.fixture()
def mock_awareness():
    awareness = MagicMock()
    awareness.on_scene_change = MagicMock()
    return awareness


@pytest.fixture()
def mock_behavior():
    behavior = MagicMock()
    behavior.state = BehaviorState.IDLE
    behavior.set_state = MagicMock()
    behavior.mark_interaction = MagicMock()
    return behavior


@pytest.fixture()
def scene_snapshot():
    """Factory for fake SceneSnapshot objects."""
    from dataclasses import dataclass, field

    @dataclass
    class FakeSnapshot:
        description: str
        timestamp: float = field(default_factory=time.time)
        has_person: bool = False
        has_text: bool = False

    return FakeSnapshot


@pytest.fixture()
def narrator(mock_ollama, mock_tts, mock_reachy, mock_awareness, mock_behavior):
    return NarratorService(
        ollama=mock_ollama,
        text_model="qwen3:8b",
        tts=mock_tts,
        reachy=mock_reachy,
        awareness=mock_awareness,
        behavior=mock_behavior,
        cooldown=30.0,
        significance_threshold="medium",
    )


class TestSignificanceDetection:
    """LLM-based scene change significance evaluation."""

    @pytest.mark.asyncio
    async def test_significant_change_triggers_narration(
        self, narrator, scene_snapshot, mock_ollama
    ):
        mock_ollama.chat.return_value = "Oh, someone just walked in!"
        prev = scene_snapshot(description="Empty room with a table")
        curr = scene_snapshot(description="A person standing by the table")

        await narrator._on_scene_change(curr, prev)

        assert narrator.narration_count == 1
        assert len(narrator.history) == 1
        assert narrator.history[0].text == "Oh, someone just walked in!"

    @pytest.mark.asyncio
    async def test_no_change_does_not_trigger_narration(
        self, narrator, scene_snapshot, mock_ollama
    ):
        mock_ollama.chat.return_value = "NONE"
        prev = scene_snapshot(description="Empty room with a table")
        curr = scene_snapshot(description="Empty room with a table, slightly different lighting")

        await narrator._on_scene_change(curr, prev)

        assert narrator.narration_count == 0
        assert len(narrator.history) == 0

    @pytest.mark.asyncio
    async def test_first_snapshot_skipped(
        self, narrator, scene_snapshot, mock_ollama
    ):
        """No comparison possible for the first ever snapshot."""
        curr = scene_snapshot(description="A room with furniture")

        await narrator._on_scene_change(curr, None)

        mock_ollama.chat.assert_not_called()
        assert narrator.narration_count == 0

    @pytest.mark.asyncio
    async def test_empty_response_treated_as_no_change(
        self, narrator, scene_snapshot, mock_ollama
    ):
        mock_ollama.chat.return_value = ""
        prev = scene_snapshot(description="A hallway")
        curr = scene_snapshot(description="A hallway, slightly brighter")

        await narrator._on_scene_change(curr, prev)

        assert narrator.narration_count == 0

    @pytest.mark.asyncio
    async def test_llm_error_handled_gracefully(
        self, narrator, scene_snapshot, mock_ollama
    ):
        mock_ollama.chat.side_effect = Exception("LLM down")
        prev = scene_snapshot(description="A room")
        curr = scene_snapshot(description="A different room")

        await narrator._on_scene_change(curr, prev)

        assert narrator.narration_count == 0


class TestCooldownEnforcement:
    """Minimum time between proactive narrations."""

    @pytest.mark.asyncio
    async def test_cooldown_prevents_rapid_narration(
        self, narrator, scene_snapshot, mock_ollama
    ):
        mock_ollama.chat.return_value = "A cat appeared on the table!"
        prev = scene_snapshot(description="Empty table")
        curr = scene_snapshot(description="Cat on the table")

        # First narration goes through
        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 1

        # Second narration blocked by cooldown
        prev2 = scene_snapshot(description="Cat on the table")
        curr2 = scene_snapshot(description="Cat jumped off the table")
        await narrator._on_scene_change(curr2, prev2)
        assert narrator.narration_count == 1  # Still 1

    @pytest.mark.asyncio
    async def test_narration_allowed_after_cooldown(
        self, narrator, scene_snapshot, mock_ollama
    ):
        mock_ollama.chat.return_value = "Something changed!"
        prev = scene_snapshot(description="Scene A")
        curr = scene_snapshot(description="Scene B")

        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 1

        # Simulate cooldown elapsed
        narrator._last_narration_time = time.time() - 31.0

        prev2 = scene_snapshot(description="Scene B")
        curr2 = scene_snapshot(description="Scene C")
        await narrator._on_scene_change(curr2, prev2)
        assert narrator.narration_count == 2


class TestStateGating:
    """Narrator only speaks when robot is idle or curious."""

    @pytest.mark.asyncio
    async def test_no_narration_during_listening(
        self, narrator, scene_snapshot, mock_ollama, mock_behavior
    ):
        mock_behavior.state = BehaviorState.LISTENING
        mock_ollama.chat.return_value = "Something happened!"
        prev = scene_snapshot(description="A")
        curr = scene_snapshot(description="B")

        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 0

    @pytest.mark.asyncio
    async def test_no_narration_during_thinking(
        self, narrator, scene_snapshot, mock_ollama, mock_behavior
    ):
        mock_behavior.state = BehaviorState.THINKING
        mock_ollama.chat.return_value = "Something happened!"
        prev = scene_snapshot(description="A")
        curr = scene_snapshot(description="B")

        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 0

    @pytest.mark.asyncio
    async def test_no_narration_during_speaking(
        self, narrator, scene_snapshot, mock_ollama, mock_behavior
    ):
        mock_behavior.state = BehaviorState.SPEAKING
        mock_ollama.chat.return_value = "Something happened!"
        prev = scene_snapshot(description="A")
        curr = scene_snapshot(description="B")

        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 0

    @pytest.mark.asyncio
    async def test_narration_allowed_when_idle(
        self, narrator, scene_snapshot, mock_ollama, mock_behavior
    ):
        mock_behavior.state = BehaviorState.IDLE
        mock_ollama.chat.return_value = "A new person arrived!"
        prev = scene_snapshot(description="Empty room")
        curr = scene_snapshot(description="Person in room")

        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 1

    @pytest.mark.asyncio
    async def test_narration_allowed_when_curious(
        self, narrator, scene_snapshot, mock_ollama, mock_behavior
    ):
        mock_behavior.state = BehaviorState.CURIOUS
        mock_ollama.chat.return_value = "The door just opened!"
        prev = scene_snapshot(description="Closed door")
        curr = scene_snapshot(description="Open door")

        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 1

    @pytest.mark.asyncio
    async def test_narration_without_behavior_engine(
        self, mock_ollama, mock_tts, mock_reachy, mock_awareness, scene_snapshot
    ):
        """Narrator should work even without a behavior engine."""
        narrator_no_behavior = NarratorService(
            ollama=mock_ollama,
            text_model="qwen3:8b",
            tts=mock_tts,
            reachy=mock_reachy,
            awareness=mock_awareness,
            behavior=None,
            cooldown=30.0,
        )
        mock_ollama.chat.return_value = "A bird landed on the windowsill!"
        prev = scene_snapshot(description="Window")
        curr = scene_snapshot(description="Bird on windowsill")

        await narrator_no_behavior._on_scene_change(curr, prev)
        assert narrator_no_behavior.narration_count == 1


class TestHistoryTracking:
    """Narration history management."""

    @pytest.mark.asyncio
    async def test_history_records_narrations(
        self, narrator, scene_snapshot, mock_ollama
    ):
        mock_ollama.chat.return_value = "A dog entered the room!"
        prev = scene_snapshot(description="Empty room")
        curr = scene_snapshot(description="Dog in room")

        await narrator._on_scene_change(curr, prev)

        assert len(narrator.history) == 1
        entry = narrator.history[0]
        assert entry.text == "A dog entered the room!"
        assert entry.scene_description == "Dog in room"
        assert entry.timestamp > 0

    @pytest.mark.asyncio
    async def test_history_capped_at_20(
        self, narrator, scene_snapshot, mock_ollama
    ):
        mock_ollama.chat.return_value = "Change noticed!"

        for i in range(25):
            narrator._last_narration_time = 0  # bypass cooldown
            prev = scene_snapshot(description=f"Scene {i}")
            curr = scene_snapshot(description=f"Scene {i + 1}")
            await narrator._on_scene_change(curr, prev)

        assert len(narrator.history) == 20
        assert narrator.narration_count == 25

    def test_narration_to_dict(self):
        n = Narration(
            text="Someone sat down!",
            scene_description="Person sitting in chair",
            timestamp=1700000000.0,
        )
        d = n.to_dict()
        assert d["text"] == "Someone sat down!"
        assert d["scene_description"] == "Person sitting in chair"
        assert d["timestamp"] == 1700000000.0


class TestSpeechIntegration:
    """TTS + Reachy speaker integration."""

    @pytest.mark.asyncio
    async def test_narration_calls_tts_and_speak(
        self, narrator, scene_snapshot, mock_ollama, mock_tts, mock_reachy
    ):
        mock_ollama.chat.return_value = "Someone walked in!"
        prev = scene_snapshot(description="Empty")
        curr = scene_snapshot(description="Person")

        await narrator._on_scene_change(curr, prev)

        mock_tts.synthesize_base64.assert_called_once_with("Someone walked in!")
        mock_reachy.speak.assert_called_once_with("base64audio", 22050)

    @pytest.mark.asyncio
    async def test_behavior_state_transitions_during_narration(
        self, narrator, scene_snapshot, mock_ollama, mock_behavior
    ):
        mock_ollama.chat.return_value = "The light turned on!"
        prev = scene_snapshot(description="Dark room")
        curr = scene_snapshot(description="Lit room")

        await narrator._on_scene_change(curr, prev)

        # Should have transitioned: SPEAKING -> ATTENTIVE
        calls = mock_behavior.set_state.call_args_list
        assert len(calls) == 2
        assert calls[0].args[0] == BehaviorState.SPEAKING
        assert calls[1].args[0] == BehaviorState.ATTENTIVE
        mock_behavior.mark_interaction.assert_called_once()


class TestEnableDisable:
    """Runtime enable/disable."""

    @pytest.mark.asyncio
    async def test_disabled_narrator_does_not_narrate(
        self, narrator, scene_snapshot, mock_ollama
    ):
        narrator.enabled = False
        mock_ollama.chat.return_value = "Big change!"
        prev = scene_snapshot(description="A")
        curr = scene_snapshot(description="B")

        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 0
        mock_ollama.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_re_enabled_narrator_works(
        self, narrator, scene_snapshot, mock_ollama
    ):
        narrator.enabled = False
        narrator.enabled = True
        mock_ollama.chat.return_value = "Something happened!"
        prev = scene_snapshot(description="A")
        curr = scene_snapshot(description="B")

        await narrator._on_scene_change(curr, prev)
        assert narrator.narration_count == 1


class TestSignificanceThreshold:
    """Different threshold levels affect the prompt."""

    @pytest.mark.asyncio
    async def test_low_threshold_prompt_includes_generous(
        self, narrator, scene_snapshot, mock_ollama
    ):
        narrator.significance_threshold = "low"
        mock_ollama.chat.return_value = "NONE"
        prev = scene_snapshot(description="Room")
        curr = scene_snapshot(description="Room, light shifted")

        await narrator._on_scene_change(curr, prev)

        call_args = mock_ollama.chat.call_args
        prompt = call_args.kwargs["messages"][0]["content"]
        assert "generous" in prompt.lower()

    @pytest.mark.asyncio
    async def test_high_threshold_prompt_includes_selective(
        self, narrator, scene_snapshot, mock_ollama
    ):
        narrator.significance_threshold = "high"
        mock_ollama.chat.return_value = "NONE"
        prev = scene_snapshot(description="Room")
        curr = scene_snapshot(description="Room, light shifted")

        await narrator._on_scene_change(curr, prev)

        call_args = mock_ollama.chat.call_args
        prompt = call_args.kwargs["messages"][0]["content"]
        assert "selective" in prompt.lower()
