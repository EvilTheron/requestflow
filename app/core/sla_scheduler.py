import json
from datetime import datetime, timedelta
from apscheduler.schedulers.background import BackgroundScheduler

from app.config import settings
from app.core.lifecycle import RequestStatus
from app.db.database import SessionLocal
from app.db.models import DecisionLog, Request, utcnow

scheduler = BackgroundScheduler()


def compute_sla_points(
    started_at: datetime,
    sla_hours: int,
    demo_sla_seconds: int | None = None,
) -> tuple[datetime, datetime]:
    """Считает предупредительный и критический пороги SLA один раз при регистрации."""
    total_sec = demo_sla_seconds if demo_sla_seconds else sla_hours * 3600
    warn_at = started_at + timedelta(seconds=int(total_sec * settings.sla_warning_ratio))
    deadline_at = started_at + timedelta(seconds=total_sec)
    return warn_at, deadline_at


def check_sla_timers() -> None:
    """Фоновая проверка сквозных таймеров SLA по всем незакрытым обращениям (Т6)."""
    db = SessionLocal()
    try:
        now = utcnow()
        active_requests = (
            db.query(Request)
            .filter(Request.status != RequestStatus.CLOSED.value)
            .all()
        )
        changed = False

        for req in active_requests:
            if not req.sla_warn_sent and now >= req.sla_warn_at:
                req.sla_warn_sent = True
                if req.sla_status == "ok":
                    req.sla_status = "warning"
                db.add(
                    DecisionLog(
                        request_id=req.id,
                        actor_type="service",
                        actor_id="requestflow-sla",
                        action="sla_warning",
                        basis=f"rule:sla_warn_{int(settings.sla_warning_ratio * 100)}pct",
                        details_json=json.dumps(
                            {
                                "status_at_trigger": req.status,
                                "deadline_at": req.sla_deadline_at.isoformat(),
                                "note": "Предупредительный порог SLA, отправлено напоминание",
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
                changed = True

            if not req.sla_escalated and now >= req.sla_deadline_at:
                req.sla_escalated = True
                req.sla_status = "breached"
                db.add(
                    DecisionLog(
                        request_id=req.id,
                        actor_type="service",
                        actor_id="requestflow-sla",
                        action="sla_escalation",
                        basis="rule:sla_deadline_breached",
                        details_json=json.dumps(
                            {
                                "status_at_trigger": req.status,
                                "escalated_to": "group_supervisor",
                                "note": "Превышен сквозной срок SLA, выполнена эскалация руководителю",
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
                changed = True

        if changed:
            db.commit()
    finally:
        db.close()


def start_sla_scheduler() -> None:
    if not scheduler.running:
        scheduler.add_job(
            check_sla_timers,
            trigger="interval",
            seconds=settings.sla_check_interval_sec,
            id="sla_monitor",
            replace_existing=True,
        )
        scheduler.start()


def stop_sla_scheduler() -> None:
    if scheduler.running:
        scheduler.shutdown(wait=False)