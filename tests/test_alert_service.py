"""Tests for the vision-based alert service."""

import time

import pytest
from unittest.mock import AsyncMock, patch

from orchestrator.services.alert_service import AlertRule, AlertService


@pytest.fixture()
def alert_service(tmp_path):
    """AlertService with mocked Ollama and no Apprise."""
    rules_file = tmp_path / "alerts.yaml"
    rules_file.write_text(
        "rules:\n"
        "  - id: test-person\n"
        "    name: Person Detected\n"
        '    condition: "A person is visible"\n'
        '    message: "Someone is here!"\n'
        "    cooldown: 60\n"
        "    enabled: true\n"
        "  - id: test-package\n"
        "    name: Package Delivery\n"
        '    condition: "A package is at the door"\n'
        '    message: "Package arrived!"\n'
        "    cooldown: 300\n"
        "    enabled: true\n"
    )
    ollama = AsyncMock()
    svc = AlertService(
        ollama=ollama,
        text_model="qwen3:8b",
        default_notify_urls=["json://localhost:9999/hook"],
        default_cooldown=300.0,
        rules_path=str(rules_file),
    )
    return svc


@pytest.fixture()
def scene_snapshot():
    """Simple mock SceneSnapshot."""
    from dataclasses import dataclass, field

    @dataclass
    class FakeSnapshot:
        description: str
        timestamp: float = field(default_factory=time.time)
        has_person: bool = False
        has_text: bool = False

    return FakeSnapshot


class TestAlertRules:
    """CRUD operations on alert rules."""

    @pytest.mark.asyncio
    async def test_load_rules_from_yaml(self, alert_service):
        await alert_service.startup()
        assert len(alert_service.rules) == 2
        names = {r.name for r in alert_service.rules}
        assert "Person Detected" in names
        assert "Package Delivery" in names

    @pytest.mark.asyncio
    async def test_add_rule(self, alert_service):
        await alert_service.startup()
        rule = AlertRule(name="Custom", condition="fire visible", message="Fire!")
        alert_service.add_rule(rule)
        assert len(alert_service.rules) == 3
        assert alert_service.get_rule(rule.id) is rule

    @pytest.mark.asyncio
    async def test_update_rule(self, alert_service):
        await alert_service.startup()
        rule = alert_service.get_rule("test-person")
        assert rule is not None
        alert_service.update_rule("test-person", {"cooldown": 999})
        assert rule.cooldown == 999

    @pytest.mark.asyncio
    async def test_delete_rule(self, alert_service):
        await alert_service.startup()
        assert alert_service.delete_rule("test-person") is True
        assert alert_service.get_rule("test-person") is None
        assert len(alert_service.rules) == 1

    @pytest.mark.asyncio
    async def test_delete_nonexistent_rule(self, alert_service):
        await alert_service.startup()
        assert alert_service.delete_rule("nope") is False

    @pytest.mark.asyncio
    async def test_default_notify_urls_applied(self, alert_service):
        await alert_service.startup()
        for rule in alert_service.rules:
            assert rule.notify_urls == ["json://localhost:9999/hook"]


class TestConditionEvaluation:
    """LLM-based condition matching."""

    @pytest.mark.asyncio
    async def test_parse_matches_single(self, alert_service):
        await alert_service.startup()
        rules = alert_service.rules
        matched = alert_service._parse_matches("1", rules)
        assert len(matched) == 1
        assert matched[0].id == rules[0].id

    @pytest.mark.asyncio
    async def test_parse_matches_multiple(self, alert_service):
        await alert_service.startup()
        rules = alert_service.rules
        matched = alert_service._parse_matches("1, 2", rules)
        assert len(matched) == 2

    @pytest.mark.asyncio
    async def test_parse_matches_none(self, alert_service):
        await alert_service.startup()
        rules = alert_service.rules
        matched = alert_service._parse_matches("none", rules)
        assert matched == []

    @pytest.mark.asyncio
    async def test_parse_matches_out_of_range(self, alert_service):
        await alert_service.startup()
        rules = alert_service.rules
        matched = alert_service._parse_matches("5, 10", rules)
        assert matched == []

    @pytest.mark.asyncio
    async def test_evaluate_conditions_calls_llm(self, alert_service):
        await alert_service.startup()
        alert_service.ollama.chat.return_value = "1"
        rules = [r for r in alert_service.rules if r.can_trigger()]
        matched = await alert_service._evaluate_conditions("A person standing", rules)
        assert len(matched) == 1
        alert_service.ollama.chat.assert_called_once()


class TestSceneChangeCallback:
    """Integration: scene change triggers alerts."""

    @pytest.mark.asyncio
    async def test_no_trigger_during_cooldown(self, alert_service, scene_snapshot):
        await alert_service.startup()
        # Set all rules as recently triggered
        for rule in alert_service.rules:
            rule.last_triggered = time.time()

        snap = scene_snapshot(description="A person waving")
        await alert_service.on_scene_change(snap, None)
        # LLM should not even be called
        alert_service.ollama.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_trigger_creates_event(self, alert_service, scene_snapshot):
        await alert_service.startup()
        alert_service.ollama.chat.return_value = "1"
        # Suppress actual notification sending
        alert_service._send_notification = AsyncMock(return_value=True)

        snap = scene_snapshot(description="A person standing at the door")
        await alert_service.on_scene_change(snap, None)

        assert len(alert_service.events) == 1
        event = alert_service.events[0]
        assert event.rule_name == alert_service.rules[0].name
        assert event.success is True

    @pytest.mark.asyncio
    async def test_no_events_when_none_match(self, alert_service, scene_snapshot):
        await alert_service.startup()
        alert_service.ollama.chat.return_value = "none"

        snap = scene_snapshot(description="Empty room")
        await alert_service.on_scene_change(snap, None)

        assert len(alert_service.events) == 0


class TestAlertCooldown:
    """Cooldown timer prevents spam."""

    def test_can_trigger_fresh_rule(self):
        rule = AlertRule(name="test", condition="x", cooldown=60)
        assert rule.can_trigger() is True

    def test_cannot_trigger_during_cooldown(self):
        rule = AlertRule(name="test", condition="x", cooldown=60)
        rule.last_triggered = time.time()
        assert rule.can_trigger() is False

    def test_can_trigger_after_cooldown(self):
        rule = AlertRule(name="test", condition="x", cooldown=60)
        rule.last_triggered = time.time() - 61
        assert rule.can_trigger() is True

    def test_disabled_rule_cannot_trigger(self):
        rule = AlertRule(name="test", condition="x", enabled=False)
        assert rule.can_trigger() is False


class TestNotificationRouting:
    """URL routing to correct sender (WhatsApp vs Apprise vs webhook)."""

    @pytest.mark.asyncio
    async def test_whatsapp_urls_routed_separately(self, alert_service):
        await alert_service.startup()
        alert_service._send_via_whatsapp = AsyncMock(return_value=True)
        alert_service._send_via_apprise = AsyncMock(return_value=True)

        urls = [
            "whatsapp://+1234567890/abc123",
            "discord://webhook_id/token",
        ]
        result = await alert_service._send_notification("test msg", urls, "Test")

        assert result is True
        # WhatsApp URL goes to whatsapp sender
        alert_service._send_via_whatsapp.assert_called_once_with(
            "test msg", ["whatsapp://+1234567890/abc123"]
        )
        # Discord URL goes to apprise
        alert_service._send_via_apprise.assert_called_once_with(
            "test msg", ["discord://webhook_id/token"], "Test"
        )

    @pytest.mark.asyncio
    async def test_only_whatsapp_urls(self, alert_service):
        await alert_service.startup()
        alert_service._send_via_whatsapp = AsyncMock(return_value=True)
        alert_service._send_via_apprise = AsyncMock(return_value=True)

        urls = ["whatsapp://+1234567890/key"]
        await alert_service._send_notification("msg", urls, "T")

        alert_service._send_via_whatsapp.assert_called_once()
        alert_service._send_via_apprise.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_urls_returns_false(self, alert_service):
        await alert_service.startup()
        result = await alert_service._send_notification("msg", [], "T")
        assert result is False


class TestAlertRuleSerialization:
    """Round-trip dict conversion."""

    def test_to_dict_and_back(self):
        rule = AlertRule(
            id="abc123",
            name="Test",
            condition="something",
            message="hello",
            notify_urls=["json://localhost"],
            cooldown=120,
        )
        d = rule.to_dict()
        restored = AlertRule.from_dict(d)
        assert restored.id == rule.id
        assert restored.name == rule.name
        assert restored.condition == rule.condition
        assert restored.notify_urls == rule.notify_urls
