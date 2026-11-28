from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, event
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def utcnow() -> datetime:
    """UTC без tzinfo, чтобы SQLite и PostgreSQL вели себя одинаково."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Request(Base):
    """Единая карточка письменного обращения клиента."""
    __tablename__ = "requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    public_number: Mapped[str] = mapped_column(String(32), unique=True, index=True, default="")
    channel: Mapped[str] = mapped_column(String(32), default="web")

    client_name: Mapped[str] = mapped_column(String(120))
    client_type: Mapped[str] = mapped_column(String(20), default="individual")  # individual | legal
    client_contact: Mapped[str] = mapped_column(String(120))

    subject: Mapped[str] = mapped_column(String(200))
    raw_text: Mapped[str] = mapped_column(Text)
    masked_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    category: Mapped[str | None] = mapped_column(String(32), nullable=True)
    impact: Mapped[str] = mapped_column(String(16), default="medium")
    urgency: Mapped[str] = mapped_column(String(16), default="medium")
    priority_code: Mapped[str] = mapped_column(String(8), default="P3")

    status: Mapped[str] = mapped_column(String(32), default="registered", index=True)
    assignee_group: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reassign_count: Mapped[int] = mapped_column(Integer, default=0)
    route_mode: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ml_suggested_category: Mapped[str | None] = mapped_column(String(32), nullable=True)
    missing_fields_json: Mapped[str] = mapped_column(Text, default="[]")
    clarification_question: Mapped[str | None] = mapped_column(Text, nullable=True)
    possible_duplicates_json: Mapped[str] = mapped_column(Text, default="[]")

    llm_entities_json: Mapped[str] = mapped_column(Text, default="{}")
    llm_status: Mapped[str | None] = mapped_column(String(32), nullable=True)

    sla_started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    sla_warn_at: Mapped[datetime] = mapped_column(DateTime)
    sla_deadline_at: Mapped[datetime] = mapped_column(DateTime)
    sla_status: Mapped[str] = mapped_column(String(16), default="ok")
    sla_warn_sent: Mapped[bool] = mapped_column(Boolean, default=False)
    sla_escalated: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    decisions: Mapped[list["DecisionLog"]] = relationship(
        back_populates="request",
        order_by="DecisionLog.id",
    )


class DecisionLog(Base):
    """Неизменяемый (append-only) журнал решений сервиса и сотрудников (Т8)."""
    __tablename__ = "decision_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    request_id: Mapped[int] = mapped_column(ForeignKey("requests.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    actor_type: Mapped[str] = mapped_column(String(16))     # service | human
    actor_id: Mapped[str] = mapped_column(String(64))       # requestflow-core | operator_1
    action: Mapped[str] = mapped_column(String(64))         # registered | sla_warning | status_changed
    basis: Mapped[str] = mapped_column(String(120))         # rule:auto_confirm | model:v1 | manual
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    details_json: Mapped[str] = mapped_column(Text, default="{}")

    request: Mapped["Request"] = relationship(back_populates="decisions")


@event.listens_for(DecisionLog, "before_update")
def _forbid_decision_update(mapper, connection, target):
    raise ValueError("DecisionLog работает в режиме append-only: изменение записей запрещено (Т8)")


@event.listens_for(DecisionLog, "before_delete")
def _forbid_decision_delete(mapper, connection, target):
    raise ValueError("DecisionLog работает в режиме append-only: удаление записей запрещено (Т8)")


class VerifiedCorrection(Base):
    """Выборка проверенных исправлений (Т5): фиксируются ТОЛЬКО решения человека."""
    __tablename__ = "verified_corrections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    request_id: Mapped[int] = mapped_column(ForeignKey("requests.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    source: Mapped[str] = mapped_column(String(32))         # specialist_return | operator_override
    actor_id: Mapped[str] = mapped_column(String(64))
    reason_code: Mapped[str] = mapped_column(String(64))    # код причины из закрытого справочника
    reason_label: Mapped[str] = mapped_column(String(160))
    old_category: Mapped[str | None] = mapped_column(String(32), nullable=True)
    correct_category: Mapped[str] = mapped_column(String(32))

    subject: Mapped[str] = mapped_column(String(200))
    masked_text: Mapped[str] = mapped_column(Text)          # храним строго маскированный текст (Закон № 99-З)
    approved_for_training: Mapped[bool] = mapped_column(Boolean, default=True)


class ModelTrainingRun(Base):
    """История версий и валидации дообучения классификатора до/после (Т5)."""
    __tablename__ = "model_training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    version: Mapped[str] = mapped_column(String(64))
    base_samples: Mapped[int] = mapped_column(Integer)
    correction_samples: Mapped[int] = mapped_column(Integer)

    accuracy_before: Mapped[float] = mapped_column(Float)
    f1_before: Mapped[float] = mapped_column(Float)
    accuracy_after: Mapped[float] = mapped_column(Float)
    f1_after: Mapped[float] = mapped_column(Float)
    accepted: Mapped[bool] = mapped_column(Boolean, default=True)
    note: Mapped[str] = mapped_column(String(255), default="")


class RuleConfig(Base):
    """Настройка порогов, SLA и маршрутизации без правки кода (сопровождаемость)."""
    __tablename__ = "rule_configs"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text)
    updated_by: Mapped[str] = mapped_column(String(64), default="system")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

class LlmMetric(Base):
    """Учёт расхода токенов и времени локальной LLM (Ollama) для 3.2 и 3.3."""
    __tablename__ = "llm_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    request_id: Mapped[int] = mapped_column(ForeignKey("requests.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    model: Mapped[str] = mapped_column(String(64))
    task: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))  # ok | disabled | blocked_injection | timeout | error
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    note: Mapped[str] = mapped_column(String(255), default="")