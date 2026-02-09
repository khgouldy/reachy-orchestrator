"""REST API for the visual object tracker (head following)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/tracker", tags=["tracker"])


# ── Helpers ──────────────────────────────────────────────────────────────

def _get_service(request: Request):
    svc = getattr(request.app.state, "tracker_service", None)
    if svc is None:
        raise HTTPException(503, detail="Tracker service not enabled")
    return svc


# ── Request models ───────────────────────────────────────────────────────

class TrackStartRequest(BaseModel):
    mode: str = Field(default="face", pattern="^(face|object)$")


# ── Endpoints ────────────────────────────────────────────────────────────

@router.post("/start")
async def tracker_start(request: Request, body: TrackStartRequest):
    """Start visual tracking in the given mode."""
    svc = _get_service(request)
    if svc.is_active:
        return {"status": "already_tracking", **svc.status()}
    svc.start(mode=body.mode)
    return {"status": "started", **svc.status()}


@router.post("/stop")
async def tracker_stop(request: Request):
    """Stop visual tracking."""
    svc = _get_service(request)
    if not svc.is_active:
        return {"status": "not_tracking"}
    svc.stop()
    return {"status": "stopped"}


@router.get("/status")
async def tracker_status(request: Request):
    """Current tracker state: active, mode, target position, FPS."""
    svc = _get_service(request)
    return svc.status()
