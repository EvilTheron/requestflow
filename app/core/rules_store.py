import copy
import json
from sqlalchemy.orm import Session

from app.core.lifecycle import RequestCategory
from app.db.models import RuleConfig

RETURN_REASONS: dict[str, str] = {
    "wrong_category": "Неверно определена категория обращения",
    "wrong_group": "Обращение относится к компетенции другого подразделения",
    "insufficient_data": "Недостаточно сведений для исполнения (нужно уточнение)",
    "priority_mismatch": "Некорректный приоритет / критичность обращения",
    "suspected_duplicate": "Возможный дубль уже открытого обращения",
}

DEFAULT_RULES: dict[str, dict] = {
    "thresholds": {
        "default": {"high": 0.70, "low": 0.45},
        "complaint": {"high": 0.85, "low": 0.50},
    },
    "routing": {
        RequestCategory.QUESTION.value: "Контакт-центр (консультации)",
        RequestCategory.SERVICE_REQUEST.value: "Отдел клиентских операций",
        RequestCategory.TECH_ISSUE.value: "Техническая поддержка (ИТ)",
        RequestCategory.COMPLAINT.value: "Подразделение по работе с жалобами",
        RequestCategory.SUGGESTION.value: "Отдел качества сервиса",
    },
    "sla_hours": {
        "P1": 2,
        "P2": 4,
        "P3": 24,
        "P4": 72,
        "P5": 120,
    },
    "llm": {
        "enabled": True,
        "model": "qwen2.5:3b",
    },
}


def ensure_default_rules(db: Session) -> None:
    """Инициализирует правила в БД при первом запуске."""
    changed = False
    for key, val in DEFAULT_RULES.items():
        if not db.query(RuleConfig).filter(RuleConfig.key == key).first():
            db.add(
                RuleConfig(
                    key=key,
                    value_json=json.dumps(val, ensure_ascii=False),
                    updated_by="system",
                )
            )
            changed = True
    if changed:
        db.commit()


def get_rule(db: Session, key: str) -> dict:
    row = db.query(RuleConfig).filter(RuleConfig.key == key).first()
    if not row:
        return copy.deepcopy(DEFAULT_RULES[key])
    return json.loads(row.value_json)


def get_all_rules(db: Session) -> dict:
    ensure_default_rules(db)
    return {key: get_rule(db, key) for key in DEFAULT_RULES}


def update_rule(db: Session, key: str, value: dict, actor_id: str = "admin") -> dict:
    if key not in DEFAULT_RULES:
        raise ValueError(f"Неизвестная группа настроек: {key}")

    row = db.query(RuleConfig).filter(RuleConfig.key == key).first()
    payload = json.dumps(value, ensure_ascii=False)
    if row:
        row.value_json = payload
        row.updated_by = actor_id
    else:
        db.add(RuleConfig(key=key, value_json=payload, updated_by=actor_id))
    db.commit()
    return value