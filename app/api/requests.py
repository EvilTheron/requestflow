import json
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.lifecycle import (
    ALLOWED_TRANSITIONS,
    Level,
    RequestStatus,
    STATUS_LABELS,
    calculate_priority,
)
from app.core.sla_scheduler import compute_sla_points
from app.db.database import get_db
from app.db.models import DecisionLog, Request, utcnow

router = APIRouter(prefix="/api/requests", tags=["requests"])


class RequestCreate(BaseModel):
    channel: str = Field(default="web")
    client_name: str = Field(min_length=2, max_length=120)
    client_type: str = Field(default="individual", pattern="^(individual|legal)$")
    client_contact: str = Field(min_length=3, max_length=120)
    subject: str = Field(min_length=3, max_length=200)
    raw_text: str = Field(min_length=5)
    impact: Level = Field(default=Level.MEDIUM)
    urgency: Level = Field(default=Level.MEDIUM)
    demo_sla_seconds: int | None = Field(default=None, ge=10, le=3600)


class StatusUpdate(BaseModel):
    new_status: RequestStatus
    actor_id: str = Field(default="operator_1")
    comment: str = Field(default="")


@router.post("")
def create_request(payload: RequestCreate, db: Session = Depends(get_db)):
    """Т1 (приём в единую карточку) + Т2 (автоподтверждение) + Т6 (старт SLA) + Т8 (журнал)."""
    now = utcnow()
    priority_code, priority_label, sla_hours = calculate_priority(payload.impact, payload.urgency)
    warn_at, deadline_at = compute_sla_points(now, sla_hours, payload.demo_sla_seconds)

    req = Request(
        channel=payload.channel,
        client_name=payload.client_name,
        client_type=payload.client_type,
        client_contact=payload.client_contact,
        subject=payload.subject,
        raw_text=payload.raw_text,
        impact=payload.impact.value,
        urgency=payload.urgency.value,
        priority_code=priority_code,
        status=RequestStatus.CONFIRMED.value,
        sla_started_at=now,
        sla_warn_at=warn_at,
        sla_deadline_at=deadline_at,
    )
    db.add(req)
    db.flush() 

    req.public_number = f"RF-{now.year}-{req.id:04d}"


    db.add(
        DecisionLog(
            request_id=req.id,
            actor_type="service",
            actor_id="requestflow-core",
            action="registered",
            basis=f"rule:priority_matrix_{priority_code}",
            details_json=json.dumps(
                {
                    "channel": req.channel,
                    "priority": priority_code,
                    "priority_label": priority_label,
                    "sla_deadline_at": deadline_at.isoformat(),
                },
                ensure_ascii=False,
            ),
        )
    )

    confirmation_text = (
        f"Ваше обращение зарегистрировано под номером {req.public_number}. "
        f"Приоритет: {priority_code} ({priority_label}). "
        f"Ориентировочный срок решения (UTC): {deadline_at.strftime('%d.%m.%Y %H:%M:%S')}."
    )

    db.add(
        DecisionLog(
            request_id=req.id,
            actor_type="service",
            actor_id="requestflow-core",
            action="auto_confirmed",
            basis="rule:auto_confirm_T2",
            details_json=json.dumps({"message": confirmation_text}, ensure_ascii=False),
        )
    )

    db.commit()
    db.refresh(req)

    return {
        "id": req.id,
        "public_number": req.public_number,
        "status": req.status,
        "priority_code": req.priority_code,
        "sla_deadline_at": req.sla_deadline_at,
        "confirmation_message": confirmation_text,
    }


@router.get("")
def list_requests(db: Session = Depends(get_db)):
    items = db.query(Request).order_by(Request.id.desc()).all()
    return [
        {
            "id": r.id,
            "public_number": r.public_number,
            "channel": r.channel,
            "client_name": r.client_name,
            "subject": r.subject,
            "priority_code": r.priority_code,
            "status": r.status,
            "status_label": STATUS_LABELS.get(RequestStatus(r.status), r.status),
            "sla_status": r.sla_status,
            "sla_deadline_at": r.sla_deadline_at,
            "created_at": r.created_at,
        }
        for r in items
    ]


@router.get("/{public_number}/status")
def check_status(public_number: str, db: Session = Depends(get_db)):
    """Т7: автоответ на запрос статуса обращения без участия оператора."""
    req = db.query(Request).filter(Request.public_number == public_number.strip()).first()
    if not req:
        raise HTTPException(status_code=404, detail="Обращение с таким номером не найдено")

    label = STATUS_LABELS.get(RequestStatus(req.status), req.status)
    reply = (
        f"Обращение {req.public_number}: текущий статус — «{label}». "
        f"Контрольный срок (UTC): {req.sla_deadline_at.strftime('%d.%m.%Y %H:%M:%S')}."
    )
    return {
        "public_number": req.public_number,
        "status": req.status,
        "status_label": label,
        "sla_status": req.sla_status,
        "sla_deadline_at": req.sla_deadline_at,
        "auto_reply": reply,
    }


@router.patch("/{request_id}/status")
def update_status(request_id: int, payload: StatusUpdate, db: Session = Depends(get_db)):
    """Смена статуса по правилам ЖЦ (табл. 1.2) без сброса сквозного таймера SLA (Т6)."""
    req = db.query(Request).filter(Request.id == request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Обращение не найдено")

    current = RequestStatus(req.status)
    if payload.new_status not in ALLOWED_TRANSITIONS.get(current, set()):
        raise HTTPException(
            status_code=400,
            detail=f"Переход {current.value} -> {payload.new_status.value} запрещён правилами ЖЦ",
        )

    old_status = req.status
    req.status = payload.new_status.value
    if payload.new_status == RequestStatus.CLOSED:
        req.closed_at = utcnow()


    db.add(
        DecisionLog(
            request_id=req.id,
            actor_type="human",
            actor_id=payload.actor_id,
            action="status_changed",
            basis="manual:lifecycle_transition",
            details_json=json.dumps(
                {"from": old_status, "to": req.status, "comment": payload.comment},
                ensure_ascii=False,
            ),
        )
    )
    db.commit()
    return {"id": req.id, "public_number": req.public_number, "status": req.status, "sla_status": req.sla_status}


@router.get("/{request_id}/decisions")
def get_decision_log(request_id: int, db: Session = Depends(get_db)):
    """Т8: выгрузка неизменяемого журнала решений по обращению."""
    req = db.query(Request).filter(Request.id == request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Обращение не найдено")

    return [
        {
            "id": d.id,
            "created_at": d.created_at,
            "actor_type": d.actor_type,
            "actor_id": d.actor_id,
            "action": d.action,
            "basis": d.basis,
            "confidence": d.confidence,
            "details": json.loads(d.details_json),
        }
        for d in req.decisions
    ]