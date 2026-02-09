"""REST API for face recognition: register, identify, and manage people."""

from __future__ import annotations

import base64

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/faces", tags=["faces"])


# ── Request/Response models ──────────────────────────────────────────────

class RegisterRequest(BaseModel):
    name: str
    frame_base64: str | None = None  # If None, capture from camera


class RegisterResponse(BaseModel):
    id: int
    name: str
    created_at: float


class IdentifyResponse(BaseModel):
    identified: bool
    person: dict | None = None
    has_face: bool = False


class PersonResponse(BaseModel):
    id: int
    name: str
    created_at: float
    last_seen: float


# ── Helpers ──────────────────────────────────────────────────────────────

def _get_service(request: Request):
    svc = getattr(request.app.state, "face_service", None)
    if svc is None:
        raise HTTPException(503, detail="Face recognition service not enabled")
    return svc


# ── Endpoints ────────────────────────────────────────────────────────────

@router.post("/register", response_model=RegisterResponse, status_code=201)
async def register_face(request: Request, body: RegisterRequest):
    """Register a new face. Captures a frame from the camera if no frame is provided."""
    svc = _get_service(request)

    frame_bytes = None
    if body.frame_base64:
        frame_bytes = base64.b64decode(body.frame_base64)

    result = await svc.register_person(name=body.name, frame_bytes=frame_bytes)
    if result is None:
        raise HTTPException(
            400,
            detail="Could not detect a face. Ensure a face is visible in the frame.",
        )
    return RegisterResponse(
        id=result["id"],
        name=result["name"],
        created_at=result["created_at"],
    )


@router.get("/identify", response_model=IdentifyResponse)
async def identify_face(request: Request):
    """Identify who is in the current camera frame."""
    svc = _get_service(request)
    result = await svc.identify_from_frame()

    if result["identified"]:
        return IdentifyResponse(
            identified=True,
            person=result["person"],
            has_face=True,
        )
    return IdentifyResponse(
        identified=False,
        person=None,
        has_face=result["embedding"] is not None,
    )


@router.get("/people", response_model=list[PersonResponse])
async def list_people(request: Request):
    """List all registered people."""
    svc = _get_service(request)
    people = await svc.list_people()
    return [PersonResponse(**p) for p in people]


@router.delete("/people/{person_id}")
async def delete_person(request: Request, person_id: int):
    """Remove a registered person."""
    svc = _get_service(request)
    deleted = await svc.delete_person(person_id)
    if not deleted:
        raise HTTPException(404, detail=f"Person {person_id} not found")
    return {"deleted": person_id}
