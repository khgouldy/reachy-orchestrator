"""Load and cache YAML prompt templates from config/prompts/."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import structlog
import yaml

logger = structlog.get_logger()

# Default directory: <project_root>/config/prompts
_DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"

DEFAULT_MODE = "conversational"


class PromptLoader:
    """Loads prompt YAML files once and caches them for the process lifetime."""

    def __init__(self, prompts_dir: Path | str | None = None):
        self._dir = Path(prompts_dir) if prompts_dir else _DEFAULT_PROMPTS_DIR
        self._cache: dict[str, dict] = {}
        self._load_all()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, mode: str | None = None) -> str:
        """Return the system_prompt string for *mode*.

        Falls back to DEFAULT_MODE if *mode* is not found.
        """
        mode = mode or DEFAULT_MODE
        entry = self._cache.get(mode)
        if entry is None:
            logger.warning("prompt_mode_not_found", mode=mode, fallback=DEFAULT_MODE)
            entry = self._cache.get(DEFAULT_MODE, {})
        return entry.get("system_prompt", "")

    def list_modes(self) -> list[str]:
        """Return a sorted list of available mode names."""
        return sorted(self._cache.keys())

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_all(self) -> None:
        if not self._dir.is_dir():
            logger.warning("prompts_dir_missing", path=str(self._dir))
            return

        for path in sorted(self._dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(path.read_text())
                if not isinstance(data, dict) or "system_prompt" not in data:
                    logger.warning("invalid_prompt_file", path=str(path))
                    continue
                mode_key = path.stem  # e.g. "conversational"
                self._cache[mode_key] = data
                logger.debug("prompt_loaded", mode=mode_key, name=data.get("name"))
            except Exception:
                logger.exception("prompt_load_error", path=str(path))


@lru_cache(maxsize=1)
def get_default_loader() -> PromptLoader:
    """Module-level singleton (useful for quick access outside of app.state)."""
    return PromptLoader()
