from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.classifier import classifier
from app.core.lifecycle import CATEGORY_LABELS
from app.core.rules_store import RETURN_REASONS, get_all_rules, update_rule
from app.core.security import require_roles  # <-- RBAC/JWT
from app.db.database import get_db
from app.db.models import LlmMetric, ModelTrainingRun, VerifiedCorrection

router = APIRouter(prefix="/api/admin", tags=["admin"])


class RulesUpdatePayload(BaseModel):
    thresholds: dict[str, dict[str, float]] | None = None
    routing: dict[str, str] | None = None
    sla_hours: dict[str, int] | None = None
    llm: dict | None = None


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
def save_rules(
    payload: RulesUpdatePayload,
    db: Session = Depends(get_db),
    user: dict = Depends(require_roles("admin")),  # <-- RBAC/JWT
):
    """Обновляет пороги уверенности, маршрутизацию, SLA и тумблер LLM без правки кода."""
    actor_id = user["username"]  # <-- RBAC/JWT

    if payload.thresholds is not None:
        for grp, vals in payload.thresholds.items():
            if not (0.0 < vals["low"] < vals["high"] <= 1.0):
                raise HTTPException(
                    status_code=400,
                    detail=f"Некорректные пороги для {grp}: должно выполняться 0 < low < high <= 1",
                )
        update_rule(db, "thresholds", payload.thresholds, actor_id)

    if payload.routing is not None:
        update_rule(db, "routing", payload.routing, actor_id)

    if payload.sla_hours is not None:
        update_rule(db, "sla_hours", payload.sla_hours, actor_id)

    if payload.llm is not None:
        update_rule(db, "llm", payload.llm, actor_id)

    return {"status": "updated", "updated_by": actor_id, "rules": get_all_rules(db)}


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
def retrain_model(
    db: Session = Depends(get_db),
    user: dict = Depends(require_roles("admin")),  # <-- RBAC/JWT
):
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
        note=f"{result['note']} (запустил: {user['username']})",  # <-- RBAC/JWT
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


@router.get("/llm-metrics")
def get_llm_metrics(db: Session = Depends(get_db)):
    """Сводка по расходу токенов и времени локальной LLM (данные для 3.2 и 3.3)."""
    rows = db.query(LlmMetric).order_by(LlmMetric.id.desc()).all()
    ok_rows = [r for r in rows if r.status == "ok"]
    ok_count = len(ok_rows)

    summary = {
        "total_calls": len(rows),
        "ok_calls": ok_count,
        "fallback_calls": sum(1 for r in rows if r.status in ("disabled", "timeout", "error")),
        "blocked_injections": sum(1 for r in rows if r.status == "blocked_injection"),
        "avg_prompt_tokens": round(sum(r.prompt_tokens for r in ok_rows) / ok_count, 1) if ok_count else 0.0,
        "avg_completion_tokens": round(sum(r.completion_tokens for r in ok_rows) / ok_count, 1) if ok_count else 0.0,
        "avg_total_tokens": round(sum(r.total_tokens for r in ok_rows) / ok_count, 1) if ok_count else 0.0,
        "avg_duration_ms": round(sum(r.duration_ms for r in ok_rows) / ok_count, 1) if ok_count else 0.0,
    }
    recent = [
        {
            "id": r.id,
            "request_id": r.request_id,
            "model": r.model,
            "status": r.status,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "total_tokens": r.total_tokens,
            "duration_ms": r.duration_ms,
            "note": r.note,
        }
        for r in rows[:20]
    ]
    return {"summary": summary, "recent": recent}