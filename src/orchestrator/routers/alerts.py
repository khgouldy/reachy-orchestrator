"""REST API for managing vision alert rules and viewing alert history."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from orchestrator.services.alert_service import AlertRule

router = APIRouter(prefix="/alerts", tags=["alerts"])


# ── Request/Response models ──────────────────────────────────────────────

class AlertRuleCreate(BaseModel):
    name: str
    condition: str
    message: str = ""
    notify_urls: list[str] = Field(default_factory=list)
    cooldown: float = 300.0
    enabled: bool = True


class AlertRuleUpdate(BaseModel):
    name: str | None = None
    condition: str | None = None
    message: str | None = None
    notify_urls: list[str] | None = None
    cooldown: float | None = None
    enabled: bool | None = None


# ── Helpers ──────────────────────────────────────────────────────────────

def _get_service(request: Request):
    svc = getattr(request.app.state, "alert_service", None)
    if svc is None:
        raise HTTPException(503, detail="Alert service not enabled")
    return svc


# ── Endpoints ────────────────────────────────────────────────────────────

@router.get("/rules")
async def list_rules(request: Request):
    """List all alert rules."""
    svc = _get_service(request)
    return {"rules": [r.to_dict() for r in svc.rules]}


@router.post("/rules", status_code=201)
async def create_rule(request: Request, body: AlertRuleCreate):
    """Create a new alert rule."""
    svc = _get_service(request)
    rule = AlertRule(
        name=body.name,
        condition=body.condition,
        message=body.message,
        notify_urls=body.notify_urls,
        cooldown=body.cooldown,
        enabled=body.enabled,
    )
    created = svc.add_rule(rule)
    return created.to_dict()


@router.get("/rules/{rule_id}")
async def get_rule(request: Request, rule_id: str):
    """Get a specific alert rule."""
    svc = _get_service(request)
    rule = svc.get_rule(rule_id)
    if not rule:
        raise HTTPException(404, detail=f"Rule {rule_id!r} not found")
    return rule.to_dict()


@router.put("/rules/{rule_id}")
async def update_rule(request: Request, rule_id: str, body: AlertRuleUpdate):
    """Update an existing alert rule."""
    svc = _get_service(request)
    updates = body.model_dump(exclude_none=True)
    rule = svc.update_rule(rule_id, updates)
    if not rule:
        raise HTTPException(404, detail=f"Rule {rule_id!r} not found")
    return rule.to_dict()


@router.delete("/rules/{rule_id}")
async def delete_rule(request: Request, rule_id: str):
    """Delete an alert rule."""
    svc = _get_service(request)
    if not svc.delete_rule(rule_id):
        raise HTTPException(404, detail=f"Rule {rule_id!r} not found")
    return {"deleted": rule_id}


@router.get("/events")
async def list_events(request: Request, limit: int = 50):
    """List recent alert trigger events (newest first)."""
    svc = _get_service(request)
    events = svc.events[-limit:]
    events.reverse()
    return {"events": [e.to_dict() for e in events]}


@router.post("/test/{rule_id}")
async def test_rule(request: Request, rule_id: str):
    """Send a test notification for a rule."""
    svc = _get_service(request)
    rule = svc.get_rule(rule_id)
    if not rule:
        raise HTTPException(404, detail=f"Rule {rule_id!r} not found")
    success = await svc.test_notification(rule_id)
    return {"rule_id": rule_id, "success": success}
