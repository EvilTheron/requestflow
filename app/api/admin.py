from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.classifier import classifier
from app.core.lifecycle import CATEGORY_LABELS
from app.core.rules_store import RETURN_REASONS, get_all_rules, update_rule
from app.db.database import get_db
from app.db.models import ModelTrainingRun, VerifiedCorrection

router = APIRouter(prefix="/api/admin", tags=["admin"])


class RulesUpdatePayload(BaseModel):
    thresholds: dict[str, dict[str, float]] | None = None
    routing: dict[str, str] | None = None
    sla_hours: dict[str, int] | None = None
    actor_id: str = Field(default="admin_1")


@router.get("/meta")
def get_meta():
    """Справочники категорий и структурированных причин возврата для UI."""
    return {
        "categories": {k.value: v for k, v in CATEGORY_LABELS.items()},
        "return_reasons": RETURN_REASONS,
        "model_version": classifier.version,
        "model_metrics": classifier.metrics,
    }


@router.get("/rules")
def list_rules(db: Session = Depends(get_db)):
    return get_all_rules(db)


@router.put("/rules")
def save_rules(payload: RulesUpdatePayload, db: Session = Depends(get_db)):
    """Обновляет пороги уверенности, маршрутизацию и SLA без правки кода и перезапуска."""
    if payload.thresholds is not None:
        for grp, vals in payload.thresholds.items():
            if not (0.0 < vals["low"] < vals["high"] <= 1.0):
                raise HTTPException(
                    status_code=400,
                    detail=f"Некорректные пороги для {grp}: должно выполняться 0 < low < high <= 1",
                )
        update_rule(db, "thresholds", payload.thresholds, payload.actor_id)

    if payload.routing is not None:
        update_rule(db, "routing", payload.routing, payload.actor_id)

    if payload.sla_hours is not None:
        update_rule(db, "sla_hours", payload.sla_hours, payload.actor_id)

    return {"status": "updated", "rules": get_all_rules(db)}


@router.get("/corrections")
def list_corrections(db: Session = Depends(get_db)):
    """Т5: просмотр выборки проверенных исправлений (только решения человека)."""
    rows = db.query(VerifiedCorrection).order_by(VerifiedCorrection.id.desc()).all()
    return [
        {
            "id": c.id,
            "request_id": c.request_id,
            "created_at": c.created_at,
            "source": c.source,
            "actor_id": c.actor_id,
            "reason_code": c.reason_code,
            "reason_label": c.reason_label,
            "old_category": c.old_category,
            "correct_category": c.correct_category,
            "subject": c.subject,
        }
        for c in rows
    ]


@router.post("/retrain")
def retrain_model(db: Session = Depends(get_db)):
    """Т5: дообучение классификатора на проверенных исправлениях с проверкой качества ДО и ПОСЛЕ."""
    rows = (
        db.query(VerifiedCorrection)
        .filter(VerifiedCorrection.approved_for_training == True)  # noqa: E712
        .all()
    )
    if not rows:
        raise HTTPException(
            status_code=400,
            detail="Выборка проверенных исправлений пуста — сначала выполните хотя бы один возврат или проверку оператором",
        )

    samples = [
        {
            "subject": c.subject,
            "masked_text": c.masked_text,
            "correct_category": c.correct_category,
        }
        for c in rows
    ]
    result = classifier.retrain_with_corrections(samples)

    run = ModelTrainingRun(
        version=result["version"],
        base_samples=result["base_samples"],
        correction_samples=result["correction_samples"],
        accuracy_before=result["accuracy_before"],
        f1_before=result["f1_before"],
        accuracy_after=result["accuracy_after"],
        f1_after=result["f1_after"],
        accepted=result["accepted"],
        note=result["note"],
    )
    db.add(run)
    db.commit()
    return result


@router.get("/training-runs")
def list_training_runs(db: Session = Depends(get_db)):
    rows = db.query(ModelTrainingRun).order_by(ModelTrainingRun.id.desc()).all()
    return [
        {
            "id": r.id,
            "created_at": r.created_at,
            "version": r.version,
            "base_samples": r.base_samples,
            "correction_samples": r.correction_samples,
            "accuracy_before": r.accuracy_before,
            "f1_before": r.f1_before,
            "accuracy_after": r.accuracy_after,
            "f1_after": r.f1_after,
            "accepted": r.accepted,
            "note": r.note,
        }
        for r in rows
    ]