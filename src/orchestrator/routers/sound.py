"""REST API for sound source localization."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/sound", tags=["sound"])


# ── Helpers ──────────────────────────────────────────────────────────────

def _get_service(request: Request):
    svc = getattr(request.app.state, "sound_localizer", None)
    if svc is None:
        raise HTTPException(503, detail="Sound localization service not enabled")
    return svc


# ── Response models ──────────────────────────────────────────────────────

class LocateResponse(BaseModel):
    direction_yaw: float
    peak_rms: float
    all_readings: dict[float, float]
    timestamp: float


class StatusResponse(BaseModel):
    monitoring: bool
    noise_floor: float
    last_direction_yaw: float | None
    last_peak_rms: float | None
    last_detection_time: float | None


class CalibrateResponse(BaseModel):
    noise_floor: float


# ── Endpoints ────────────────────────────────────────────────────────────

@router.post("/locate", response_model=LocateResponse)
async def locate_sound(request: Request):
    """Trigger a localization sweep now. Returns the estimated direction."""
    svc = _get_service(request)
    result = await svc.locate()
    return LocateResponse(
        direction_yaw=result.direction_yaw,
        peak_rms=result.peak_rms,
        all_readings=result.all_readings,
        timestamp=result.timestamp,
    )


@router.get("/status", response_model=StatusResponse)
async def sound_status(request: Request):
    """Monitoring status, noise floor, and last detected direction."""
    svc = _get_service(request)
    last = svc.last_result
    return StatusResponse(
        monitoring=svc.monitoring,
        noise_floor=svc.noise_floor,
        last_direction_yaw=last.direction_yaw if last else None,
        last_peak_rms=last.peak_rms if last else None,
        last_detection_time=last.timestamp if last else None,
    )


@router.post("/calibrate", response_model=CalibrateResponse)
async def calibrate_noise(request: Request):
    """Re-calibrate the ambient noise floor."""
    svc = _get_service(request)
    noise_floor = await svc.calibrate()
    return CalibrateResponse(noise_floor=noise_floor)
