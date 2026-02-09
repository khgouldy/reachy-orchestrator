"""Vision-based alerting: detect conditions and notify via any channel.

Hooks into the awareness service's scene-change callbacks, evaluates a set of
alert rules against each scene description using the LLM, and dispatches
notifications through Apprise (Discord, email, Slack, Telegram, webhooks, etc.)
plus custom WhatsApp support via CallMeBot.

Notification URL formats:
  Discord:   discord://webhook_id/webhook_token
  Email:     mailto://user:pass@gmail.com
  WhatsApp:  whatsapp://PHONE_NUMBER/APIKEY  (via CallMeBot)
  Webhook:   json://your-server.com/hooks/reachy
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote_plus

import structlog
import yaml

if TYPE_CHECKING:
    from orchestrator.services.awareness_service import SceneSnapshot
    from orchestrator.services.ollama_client import OllamaClient

logger = structlog.get_logger()

# ── Prompt for batch condition evaluation ────────────────────────────────

CONDITION_EVAL_PROMPT = """\
You are a vision alert evaluator. Given a scene description from a camera,
determine which alert conditions are currently TRUE.

Scene description:
"{scene}"

Active alert conditions:
{conditions}

Reply with ONLY the numbers of conditions that are clearly true based on the
scene description, comma-separated. If none match, reply "none".
Do not explain. Do not add extra text. Just the numbers or "none"."""


@dataclass
class AlertRule:
    """A single alert condition with notification targets."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str = ""
    condition: str = ""  # Natural language: "a person is at the door"
    message: str = ""  # Custom notification text
    notify_urls: list[str] = field(default_factory=list)  # Apprise URLs
    cooldown: float = 300.0  # Seconds between re-triggers
    enabled: bool = True
    last_triggered: float = 0.0

    def can_trigger(self) -> bool:
        return self.enabled and (time.time() - self.last_triggered) >= self.cooldown

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "condition": self.condition,
            "message": self.message,
            "notify_urls": self.notify_urls,
            "cooldown": self.cooldown,
            "enabled": self.enabled,
            "last_triggered": self.last_triggered,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AlertRule:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class AlertEvent:
    """Record of a triggered alert."""

    rule_id: str
    rule_name: str
    condition: str
    scene_description: str
    message_sent: str
    timestamp: float = field(default_factory=time.time)
    notify_urls: list[str] = field(default_factory=list)
    success: bool = True

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "condition": self.condition,
            "scene_description": self.scene_description,
            "message_sent": self.message_sent,
            "timestamp": self.timestamp,
            "notify_urls": self.notify_urls,
            "success": self.success,
        }


class AlertService:
    """Evaluates alert rules against scene snapshots and dispatches notifications."""

    def __init__(
        self,
        ollama: OllamaClient,
        text_model: str,
        default_notify_urls: list[str] | None = None,
        default_cooldown: float = 300.0,
        rules_path: str = "config/alerts.yaml",
    ):
        self.ollama = ollama
        self.text_model = text_model
        self._rules: dict[str, AlertRule] = {}
        self._events: list[AlertEvent] = []
        self._max_events = 200
        self._default_notify_urls = default_notify_urls or []
        self._default_cooldown = default_cooldown
        self._rules_path = Path(rules_path)
        self._apprise = None

    async def startup(self):
        """Load rules from YAML and initialize Apprise."""
        self._load_rules_from_yaml()
        try:
            import apprise

            self._apprise = apprise.Apprise()
            logger.info("alert_apprise_available", services="100+")
        except ImportError:
            logger.warning(
                "alert_apprise_not_installed",
                hint="pip install apprise for Discord/Slack/email/SMS notifications. "
                "Falling back to webhook-only mode.",
            )
        logger.info(
            "alert_service_started",
            rules_loaded=len(self._rules),
            default_notify=len(self._default_notify_urls),
        )

    async def shutdown(self):
        logger.info("alert_service_shutdown")

    # ── Rule management ──────────────────────────────────────────────────

    def _load_rules_from_yaml(self):
        """Seed rules from config/alerts.yaml if it exists."""
        if not self._rules_path.exists():
            logger.debug("alert_no_yaml", path=str(self._rules_path))
            return
        try:
            data = yaml.safe_load(self._rules_path.read_text())
            for rule_data in data.get("rules", []):
                # Apply defaults
                if not rule_data.get("notify_urls") and self._default_notify_urls:
                    rule_data["notify_urls"] = list(self._default_notify_urls)
                if "cooldown" not in rule_data:
                    rule_data["cooldown"] = self._default_cooldown
                rule = AlertRule.from_dict(rule_data)
                self._rules[rule.id] = rule
            logger.info("alert_rules_loaded", count=len(self._rules))
        except Exception:
            logger.exception("alert_yaml_load_error")

    @property
    def rules(self) -> list[AlertRule]:
        return list(self._rules.values())

    def get_rule(self, rule_id: str) -> AlertRule | None:
        return self._rules.get(rule_id)

    def add_rule(self, rule: AlertRule) -> AlertRule:
        if not rule.notify_urls and self._default_notify_urls:
            rule.notify_urls = list(self._default_notify_urls)
        self._rules[rule.id] = rule
        logger.info("alert_rule_added", id=rule.id, name=rule.name)
        return rule

    def update_rule(self, rule_id: str, updates: dict) -> AlertRule | None:
        rule = self._rules.get(rule_id)
        if not rule:
            return None
        for key, value in updates.items():
            if hasattr(rule, key) and key != "id":
                setattr(rule, key, value)
        logger.info("alert_rule_updated", id=rule_id)
        return rule

    def delete_rule(self, rule_id: str) -> bool:
        if rule_id in self._rules:
            del self._rules[rule_id]
            logger.info("alert_rule_deleted", id=rule_id)
            return True
        return False

    @property
    def events(self) -> list[AlertEvent]:
        return list(self._events)

    # ── Scene evaluation (awareness callback) ────────────────────────────

    async def on_scene_change(self, current: SceneSnapshot, previous: SceneSnapshot | None):
        """Called by awareness service on each new scene snapshot."""
        active_rules = [r for r in self._rules.values() if r.can_trigger()]
        if not active_rules:
            return

        matched = await self._evaluate_conditions(current.description, active_rules)
        if matched:
            # Dispatch in parallel
            tasks = [self._trigger_rule(rule, current) for rule in matched]
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _evaluate_conditions(
        self, scene_desc: str, rules: list[AlertRule]
    ) -> list[AlertRule]:
        """Ask the LLM which conditions match the current scene."""
        conditions_text = "\n".join(
            f"{i + 1}. {rule.condition}" for i, rule in enumerate(rules)
        )
        prompt = CONDITION_EVAL_PROMPT.format(scene=scene_desc, conditions=conditions_text)

        try:
            response = await self.ollama.chat(
                model=self.text_model,
                messages=[{"role": "user", "content": prompt}],
            )
            return self._parse_matches(response.strip(), rules)
        except Exception:
            logger.exception("alert_eval_error")
            return []

    def _parse_matches(self, response: str, rules: list[AlertRule]) -> list[AlertRule]:
        """Parse LLM response like '1, 3' into matched rules."""
        if "none" in response.lower():
            return []
        matched = []
        for token in response.replace(",", " ").split():
            token = token.strip().rstrip(".")
            if token.isdigit():
                idx = int(token) - 1  # 1-indexed in prompt
                if 0 <= idx < len(rules):
                    matched.append(rules[idx])
        return matched

    # ── Notification dispatch ────────────────────────────────────────────

    async def _trigger_rule(self, rule: AlertRule, scene: SceneSnapshot):
        """Send notification for a triggered rule."""
        rule.last_triggered = time.time()
        message = self._format_message(rule, scene)
        notify_urls = rule.notify_urls or self._default_notify_urls

        success = await self._send_notification(message, notify_urls, rule.name)

        event = AlertEvent(
            rule_id=rule.id,
            rule_name=rule.name,
            condition=rule.condition,
            scene_description=scene.description,
            message_sent=message,
            notify_urls=notify_urls,
            success=success,
        )
        self._events.append(event)
        if len(self._events) > self._max_events:
            self._events = self._events[-self._max_events :]

        logger.info(
            "alert_triggered",
            rule=rule.name,
            condition=rule.condition,
            scene=scene.description[:80],
            success=success,
        )

    def _format_message(self, rule: AlertRule, scene: SceneSnapshot) -> str:
        """Build the notification message."""
        title = f"Reachy Alert: {rule.name}"
        body = rule.message or f"Condition met: {rule.condition}"
        return f"{title}\n\n{body}\n\nScene: {scene.description}"

    async def _send_notification(
        self, message: str, notify_urls: list[str], title: str = ""
    ) -> bool:
        """Route each URL to the right sender: WhatsApp, Apprise, or webhook."""
        if not notify_urls:
            logger.warning("alert_no_notify_urls", title=title)
            return False

        whatsapp_urls = [u for u in notify_urls if u.startswith("whatsapp://")]
        other_urls = [u for u in notify_urls if not u.startswith("whatsapp://")]

        results = []

        if whatsapp_urls:
            results.append(await self._send_via_whatsapp(message, whatsapp_urls))

        if other_urls:
            if self._apprise is not None:
                results.append(await self._send_via_apprise(message, other_urls, title))
            else:
                results.append(await self._send_via_webhook(message, other_urls))

        return any(results)

    async def _send_via_whatsapp(self, message: str, urls: list[str]) -> bool:
        """Send WhatsApp messages via CallMeBot free API.

        URL format: whatsapp://PHONE_NUMBER/APIKEY
        Setup: https://www.callmebot.com/blog/free-api-whatsapp-messages/
          1. Add +34 644 52 74 88 to your contacts
          2. Send "I allow callmebot to send me messages" via WhatsApp
          3. You'll receive your API key
        """
        import httpx

        any_success = False
        async with httpx.AsyncClient(timeout=15.0) as client:
            for url in urls:
                try:
                    # Parse whatsapp://PHONE/APIKEY
                    parts = url.replace("whatsapp://", "").split("/", 1)
                    if len(parts) != 2:
                        logger.error("alert_whatsapp_bad_url", hint="Use whatsapp://PHONE/APIKEY")
                        continue
                    phone, apikey = parts[0], parts[1]
                    encoded_msg = quote_plus(message)
                    api_url = (
                        f"https://api.callmebot.com/whatsapp.php"
                        f"?phone={phone}&text={encoded_msg}&apikey={apikey}"
                    )
                    resp = await client.get(api_url)
                    if resp.is_success:
                        any_success = True
                        logger.debug("alert_whatsapp_sent", phone=phone[:6] + "***")
                    else:
                        logger.warning(
                            "alert_whatsapp_failed",
                            status=resp.status_code,
                            body=resp.text[:100],
                        )
                except Exception:
                    logger.exception("alert_whatsapp_error")
        return any_success

    async def _send_via_apprise(
        self, message: str, notify_urls: list[str], title: str
    ) -> bool:
        import apprise

        ap = apprise.Apprise()
        for url in notify_urls:
            ap.add(url)

        loop = asyncio.get_event_loop()
        try:
            success = await loop.run_in_executor(
                None, lambda: ap.notify(body=message, title=title)
            )
            return success
        except Exception:
            logger.exception("alert_apprise_send_error")
            return False

    async def _send_via_webhook(self, message: str, notify_urls: list[str]) -> bool:
        """Simple HTTP POST fallback for json:// or http:// URLs."""
        import httpx

        any_success = False
        async with httpx.AsyncClient(timeout=10.0) as client:
            for url in notify_urls:
                raw_url = url
                for prefix in ("json://", "jsons://"):
                    if url.startswith(prefix):
                        scheme = "https" if prefix.startswith("jsons") else "http"
                        raw_url = f"{scheme}://{url[len(prefix):]}"
                        break

                try:
                    resp = await client.post(
                        raw_url,
                        json={"text": message, "content": message},
                    )
                    if resp.is_success:
                        any_success = True
                except Exception:
                    logger.exception("alert_webhook_error", url=raw_url[:50])
        return any_success

    # ── Test helper ──────────────────────────────────────────────────────

    async def test_notification(self, rule_id: str) -> bool:
        """Send a test notification for a specific rule."""
        rule = self._rules.get(rule_id)
        if not rule:
            return False
        message = f"Test alert: {rule.name}\n\nThis is a test notification for condition: {rule.condition}"
        notify_urls = rule.notify_urls or self._default_notify_urls
        return await self._send_notification(message, notify_urls, f"Test: {rule.name}")
