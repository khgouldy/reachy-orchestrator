"""REST API for the proactive scene narrator."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/narrator", tags=["narrator"])


# ── Helpers ──────────────────────────────────────────────────────────────

def _get_service(request: Request):
    svc = getattr(request.app.state, "narrator_service", None)
    if svc is None:
        raise HTTPException(503, detail="Narrator service not enabled")
    return svc


# ── Request models ───────────────────────────────────────────────────────

class NarratorToggle(BaseModel):
    enabled: bool


# ── Endpoints ────────────────────────────────────────────────────────────

@router.get("/status")
async def narrator_status(request: Request):
    """Is narrator active, last narration time, narration count."""
    svc = _get_service(request)
    return {
        "enabled": svc.enabled,
        "last_narration_time": svc.last_narration_time,
        "narration_count": svc.narration_count,
        "cooldown_seconds": svc.cooldown,
        "significance_threshold": svc.significance_threshold,
    }


@router.post("/enable")
async def narrator_enable(request: Request, body: NarratorToggle):
    """Enable or disable the narrator at runtime."""
    svc = _get_service(request)
    svc.enabled = body.enabled
    return {"enabled": svc.enabled}


@router.get("/history")
async def narrator_history(request: Request, limit: int = 20):
    """Recent narrations (last 20)."""
    svc = _get_service(request)
    narrations = svc.history[-limit:]
    narrations.reverse()
    return {"narrations": [n.to_dict() for n in narrations]}
