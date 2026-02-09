"""LLM function-calling / tool execution for robot control.

Defines the tools the LLM can invoke (look, express, remember, capture, etc.)
and executes them against the reachy client and other services.  Works with
Ollama's OpenAI-compatible tool calling format.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from orchestrator.services.memory_service import MemoryService
    from orchestrator.services.face_service import FaceService
    from orchestrator.services.reachy_client import ReachyClient

logger = structlog.get_logger()

# ── Tool definitions (OpenAI function-calling schema) ────────────────────

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "look_at",
            "description": "Move the robot's head to look in a direction. Use this when referring to something spatially, showing interest, or following someone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "yaw": {
                        "type": "number",
                        "description": "Horizontal rotation in degrees. Negative = look left, positive = look right. Range: -45 to 45.",
                    },
                    "pitch": {
                        "type": "number",
                        "description": "Vertical rotation in degrees. Negative = look up, positive = look down. Range: -30 to 30.",
                    },
                },
                "required": ["yaw", "pitch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "express",
            "description": "Show an emotion or expression. Use this to accompany your verbal response with appropriate body language.",
            "parameters": {
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": ["happy", "sad", "surprised", "thinking", "confused", "greeting", "nod_yes", "shake_no"],
                        "description": "The emotion to express.",
                    },
                    "intensity": {
                        "type": "number",
                        "description": "How strongly to express (0.0 to 1.0). Default 0.7.",
                    },
                },
                "required": ["emotion"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "Store an important fact about the user for future conversations. Use when the user shares personal info, preferences, or something worth remembering.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "The fact to remember, stated clearly. E.g. 'User's name is Kevin' or 'User prefers dark mode'.",
                    },
                    "category": {
                        "type": "string",
                        "enum": ["personal", "preference", "project", "skill", "event", "general"],
                        "description": "Category of the memory.",
                    },
                },
                "required": ["fact", "category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "look_around",
            "description": "Scan the environment by looking in multiple directions. Use when curious, searching for something, or surveying the room.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "enum": ["scan_left_right", "scan_up_down", "look_behind"],
                        "description": "The scanning pattern to use.",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiggle_antennas",
            "description": "Wiggle the robot's antennas playfully. Use to show excitement, amusement, or to be endearing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "style": {
                        "type": "string",
                        "enum": ["excited", "curious", "playful"],
                        "description": "The wiggle style.",
                    },
                },
                "required": ["style"],
            },
        },
    },
]


class ToolExecutor:
    """Executes tool calls returned by the LLM against robot hardware and services."""

    def __init__(
        self,
        reachy_client: ReachyClient,
        memory_service: MemoryService | None = None,
        face_service: FaceService | None = None,
    ):
        self.reachy = reachy_client
        self.memory = memory_service
        self.face_service: FaceService | None = face_service

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool call and return a result description."""
        handler = getattr(self, f"_tool_{tool_name}", None)
        if handler is None:
            logger.warning("unknown_tool", tool=tool_name)
            return f"Unknown tool: {tool_name}"
        try:
            result = await handler(arguments)
            logger.info("tool_executed", tool=tool_name, args=arguments)
            return result
        except Exception as e:
            logger.error("tool_execution_error", tool=tool_name, error=str(e))
            return f"Tool error: {e}"

    async def execute_tool_calls(self, tool_calls: list[dict]) -> list[dict]:
        """Execute a batch of tool calls from the LLM response.

        Returns a list of tool result messages for feeding back to the LLM.
        """
        results = []
        for call in tool_calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            args_raw = fn.get("arguments", "{}")
            if isinstance(args_raw, str):
                try:
                    args = json.loads(args_raw)
                except json.JSONDecodeError:
                    args = {}
            else:
                args = args_raw

            result_text = await self.execute(name, args)
            results.append({
                "role": "tool",
                "content": result_text,
            })
        return results

    # ── Individual tool handlers ─────────────────────────────────────────

    async def _tool_look_at(self, args: dict) -> str:
        yaw = max(-45, min(45, args.get("yaw", 0)))
        pitch = max(-30, min(30, args.get("pitch", 0)))
        await self.reachy.move(
            head={"roll": 0, "pitch": pitch, "yaw": yaw},
            duration=0.5,
        )
        direction_parts = []
        if yaw < -10:
            direction_parts.append("left")
        elif yaw > 10:
            direction_parts.append("right")
        if pitch < -10:
            direction_parts.append("up")
        elif pitch > 10:
            direction_parts.append("down")
        direction = " and ".join(direction_parts) if direction_parts else "forward"
        return f"Now looking {direction}."

    async def _tool_express(self, args: dict) -> str:
        emotion = args.get("emotion", "happy")
        intensity = max(0.0, min(1.0, args.get("intensity", 0.7)))
        await self.reachy.expression(emotion, intensity)
        return f"Expressing {emotion} (intensity {intensity})."

    async def _tool_remember(self, args: dict) -> str:
        fact = args.get("fact", "")
        category = args.get("category", "general")
        if not fact:
            return "No fact provided."
        if self.memory:
            # Auto-tag with person_id if face recognition is active
            person_id = None
            person_name = None
            if self.face_service and self.face_service.current_person:
                person_id = self.face_service.current_person["id"]
                person_name = self.face_service.current_person["name"]
            await self.memory.store(fact, category, person_id=person_id)
            if person_name:
                return f"Remembered about {person_name}: {fact}"
            return f"Remembered: {fact}"
        return "Memory not available."

    async def _tool_look_around(self, args: dict) -> str:
        pattern = args.get("pattern", "scan_left_right")
        if pattern == "scan_left_right":
            for yaw in [-30, 0, 30, 0]:
                await self.reachy.move(head={"roll": 0, "pitch": 0, "yaw": yaw}, duration=0.4)
        elif pattern == "scan_up_down":
            for pitch in [-20, 0, 20, 0]:
                await self.reachy.move(head={"roll": 0, "pitch": pitch, "yaw": 0}, duration=0.4)
        elif pattern == "look_behind":
            for yaw in [-45, 45, 0]:
                await self.reachy.move(head={"roll": 0, "pitch": 0, "yaw": yaw}, duration=0.5)
        return f"Scanned surroundings ({pattern})."

    async def _tool_wiggle_antennas(self, args: dict) -> str:
        style = args.get("style", "playful")
        if style == "excited":
            positions = [[30, -30], [-30, 30], [20, -20], [0, 0]]
        elif style == "curious":
            positions = [[20, 0], [0, 20], [10, 10], [0, 0]]
        else:  # playful
            positions = [[15, -15], [-15, 15], [0, 0]]
        for pos in positions:
            await self.reachy.move(antennas=pos, duration=0.3)
        return f"Antennas wiggled ({style})."
