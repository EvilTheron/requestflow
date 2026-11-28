import json
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.lifecycle import (
    ALLOWED_TRANSITIONS,
    CATEGORY_LABELS,
    Level,
    RequestCategory,
    RequestStatus,
    STATUS_LABELS,
)
from app.core.pipeline import (
    apply_client_clarification,
    confirm_by_operator,
    process_new_request,
    return_by_specialist,
)
from app.core.security import require_roles  # <-- RBAC/JWT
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
    impact: Level | None = Field(default=None)
    urgency: Level | None = Field(default=None)
    demo_sla_seconds: int | None = Field(default=None, ge=10, le=3600)
    simulate_ml_failure: bool = Field(default=False)


class StatusUpdate(BaseModel):
    new_status: RequestStatus
    comment: str = Field(default="")


class ClarificationPayload(BaseModel):
    extra_text: str = Field(min_length=3)


class OperatorConfirmPayload(BaseModel):
    category: RequestCategory
    comment: str = Field(default="")


class SpecialistReturnPayload(BaseModel):
    reason_code: str
    correct_category: RequestCategory | None = None
    comment: str = Field(default="")


@router.post("")
def create_request(payload: RequestCreate, db: Session = Depends(get_db)):
    req, confirmation_text = process_new_request(
        db,
        channel=payload.channel,
        client_name=payload.client_name,
        client_type=payload.client_type,
        client_contact=payload.client_contact,
        subject=payload.subject,
        raw_text=payload.raw_text,
        explicit_impact=payload.impact,
        explicit_urgency=payload.urgency,
        demo_sla_seconds=payload.demo_sla_seconds,
        simulate_ml_failure=payload.simulate_ml_failure,
    )
    return {
        "id": req.id,
        "public_number": req.public_number,
        "category": req.category,
        "ml_suggested_category": req.ml_suggested_category,
        "confidence": req.confidence,
        "route_mode": req.route_mode,
        "status": req.status,
        "assignee_group": req.assignee_group,
        "priority_code": req.priority_code,
        "clarification_question": req.clarification_question,
        "possible_duplicates": json.loads(req.possible_duplicates_json),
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
            "category": r.category,
            "category_label": CATEGORY_LABELS.get(RequestCategory(r.category), "Не определена")
            if r.category
            else f"Подсказка: {r.ml_suggested_category or 'нет'}",
            "confidence": r.confidence,
            "route_mode": r.route_mode,
            "assignee_group": r.assignee_group,
            "priority_code": r.priority_code,
            "status": r.status,
            "status_label": STATUS_LABELS.get(RequestStatus(r.status), r.status),
            "clarification_question": r.clarification_question,
            "possible_duplicates": json.loads(r.possible_duplicates_json or "[]"),
            "reassign_count": r.reassign_count,
            "llm_status": r.llm_status,
            "llm_entities": json.loads(r.llm_entities_json or "{}"),
            "sla_status": r.sla_status,
            "sla_deadline_at": r.sla_deadline_at,
        }
        for r in items
    ]


@router.post("/{request_id}/clarify")
def submit_clarification(request_id: int, payload: ClarificationPayload, db: Session = Depends(get_db)):
    """Т3: клиент досылает недостающие сведения без сброса SLA."""
    req = db.query(Request).filter(Request.id == request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Обращение не найдено")
    try:
        req = apply_client_clarification(db, req, payload.extra_text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "id": req.id,
        "public_number": req.public_number,
        "status": req.status,
        "assignee_group": req.assignee_group,
        "clarification_question": req.clarification_question,
    }


@router.post("/{request_id}/operator-confirm")
def operator_confirm(
    request_id: int,
    payload: OperatorConfirmPayload,
    db: Session = Depends(get_db),
    user: dict = Depends(require_roles("operator", "admin")),  # <-- RBAC/JWT
):
    """Т4: ручное подтверждение оператором -> сразу на назначение без повторного вызова ML."""
    req = db.query(Request).filter(Request.id == request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Обращение не найдено")
    try:
        req = confirm_by_operator(
            db, req, payload.category, user["username"], payload.comment  # <-- RBAC/JWT
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "id": req.id,
        "public_number": req.public_number,
        "category": req.category,
        "status": req.status,
        "assignee_group": req.assignee_group,
        "clarification_question": req.clarification_question,
    }


@router.post("/{request_id}/return")
def specialist_return(
    request_id: int,
    payload: SpecialistReturnPayload,
    db: Session = Depends(get_db),
    user: dict = Depends(require_roles("specialist", "admin")),  # <-- RBAC/JWT
):
    """Т5: возврат обращения специалистом с обязательной причиной из справочника."""
    req = db.query(Request).filter(Request.id == request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Обращение не найдено")
    try:
        req = return_by_specialist(
            db,
            req,
            reason_code=payload.reason_code,
            correct_category=payload.correct_category,
            actor_id=user["username"],  # <-- RBAC/JWT
            comment=payload.comment,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "id": req.id,
        "public_number": req.public_number,
        "category": req.category,
        "status": req.status,
        "assignee_group": req.assignee_group,
        "reassign_count": req.reassign_count,
        "priority_code": req.priority_code,
    }


@router.get("/{public_number}/status")
def check_status(public_number: str, db: Session = Depends(get_db)):
    req = db.query(Request).filter(Request.public_number == public_number.strip()).first()
    if not req:
        raise HTTPException(status_code=404, detail="Обращение с таким номером не найдено")
    label = STATUS_LABELS.get(RequestStatus(req.status), req.status)
    reply = (
        f"Обращение {req.public_number}: текущий статус — «{label}». "
        f"Контрольный срок (UTC): {req.sla_deadline_at.strftime('%d.%m.%Y %H:%M:%S')}."
    )
    if req.clarification_question:
        reply += f" Ожидается ответ на уточнение: {req.clarification_question}"
    return {
        "public_number": req.public_number,
        "status": req.status,
        "status_label": label,
        "sla_status": req.sla_status,
        "auto_reply": reply,
    }


@router.patch("/{request_id}/status")
def update_status(
    request_id: int,
    payload: StatusUpdate,
    db: Session = Depends(get_db),
    user: dict = Depends(require_roles("operator", "specialist", "admin")),  # <-- RBAC/JWT
):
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
            actor_id=user["username"],  # <-- RBAC/JWT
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