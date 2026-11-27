import json
from sqlalchemy.orm import Session

from app.core.classifier import ClassificationResult, classifier
from app.core.completeness import check_completeness, find_possible_duplicates
from app.core.lifecycle import (
    CATEGORY_LABELS,
    Level,
    RequestCategory,
    RequestStatus,
    calculate_priority,
)
from app.core.pii_masker import mask_pii
from app.core.sla_scheduler import compute_sla_points
from app.db.models import DecisionLog, Request, utcnow

# Маппинг 5 видов обращений -> профильная группа исполнителей
ROUTING_TABLE: dict[str, str] = {
    RequestCategory.QUESTION.value: "Контакт-центр (консультации)",
    RequestCategory.SERVICE_REQUEST.value: "Отдел клиентских операций",
    RequestCategory.TECH_ISSUE.value: "Техническая поддержка (ИТ)",
    RequestCategory.COMPLAINT.value: "Подразделение по работе с жалобами",
    RequestCategory.SUGGESTION.value: "Отдел качества сервиса",
}

# Базовые (влияние, срочность) по виду обращения, если не заданы явно
CATEGORY_DEFAULT_IMPACT_URGENCY: dict[str, tuple[Level, Level]] = {
    RequestCategory.COMPLAINT.value: (Level.HIGH, Level.MEDIUM),
    RequestCategory.TECH_ISSUE.value: (Level.MEDIUM, Level.HIGH),
    RequestCategory.SERVICE_REQUEST.value: (Level.MEDIUM, Level.MEDIUM),
    RequestCategory.QUESTION.value: (Level.LOW, Level.MEDIUM),
    RequestCategory.SUGGESTION.value: (Level.LOW, Level.LOW),
}

# Резервный классификатор по правилам (на случай отказа ML-модуля)
FALLBACK_KEYWORDS: dict[str, list[str]] = {
    "complaint": ["жалоб", "претенз", "незакон", "требую", "компенсац", "груб", "двойн"],
    "tech_issue": ["ошибк", "сбой", "не могу войти", "вылета", "502", "500", "таймаут", "не работает"],
    "service_request": ["подключ", "отключ", "смена тарифа", "акт сверки", "заявк", "приостанов"],
    "suggestion": ["предлага", "отзыв", "благодар", "спасибо", "удобно добавить"],
    "question": ["подскажите", "уточните", "какие условия", "сколько стоит", "график"],
}


def _fallback_rule_classify(masked_text: str) -> tuple[str | None, list[str]]:
    low = masked_text.lower()
    for cat, words in FALLBACK_KEYWORDS.items():
        matched = [w for w in words if w in low]
        if matched:
            return cat, matched
    return None, []


def _resolve_impact_urgency(
    category: str | None,
    client_type: str,
    explicit_impact: Level | None,
    explicit_urgency: Level | None,
) -> tuple[Level, Level]:
    base_imp, base_urg = CATEGORY_DEFAULT_IMPACT_URGENCY.get(
        category or "", (Level.MEDIUM, Level.MEDIUM)
    )
    impact = explicit_impact or base_imp
    urgency = explicit_urgency or base_urg

    # Атрибут «юрлицо» повышает влияние на ступень (из 1.1 и 3.1), если влияние не задано вручную
    if explicit_impact is None and client_type == "legal":
        if impact == Level.LOW:
            impact = Level.MEDIUM
        elif impact == Level.MEDIUM:
            impact = Level.HIGH
    return impact, urgency


def _log_decision(
    db: Session,
    request_id: int,
    actor_type: str,
    actor_id: str,
    action: str,
    basis: str,
    details: dict,
    confidence: float | None = None,
) -> None:
    db.add(
        DecisionLog(
            request_id=request_id,
            actor_type=actor_type,
            actor_id=actor_id,
            action=action,
            basis=basis,
            confidence=confidence,
            details_json=json.dumps(details, ensure_ascii=False),
        )
    )


def process_new_request(
    db: Session,
    *,
    channel: str,
    client_name: str,
    client_type: str,
    client_contact: str,
    subject: str,
    raw_text: str,
    explicit_impact: Level | None = None,
    explicit_urgency: Level | None = None,
    demo_sla_seconds: int | None = None,
    simulate_ml_failure: bool = False,
) -> tuple[Request, str]:
    """Полный входной конвейер RequestFlow: Т1 -> ПД -> Дубли -> Т4 (или fallback) -> Т3 -> Т2 -> Т6 -> Т8."""
    now = utcnow()
    combined_raw = f"{subject}. {raw_text}"
    mask_res = mask_pii(combined_raw)

    # Ищем возможные дубли ДО создания новой записи
    open_rows = (
        db.query(Request.public_number, Request.client_contact, Request.masked_text)
        .filter(Request.status != RequestStatus.CLOSED.value)
        .all()
    )
    duplicates = find_possible_duplicates(client_contact, mask_res.masked_text, open_rows)

    # Классификация (Т4) с двухуровневым резервным режимом
    clf_res: ClassificationResult | None = None
    fallback_basis: str | None = None
    fallback_features: list[str] = []
    predicted_category: str | None = None
    route_mode = "operator_manual"
    confidence: float | None = None

    try:
        if simulate_ml_failure:
            raise RuntimeError("Имитация недоступности ML-классификатора")
        clf_res = classifier.predict(mask_res.masked_text)
        predicted_category = clf_res.category
        confidence = clf_res.confidence
        route_mode = clf_res.route_mode
    except Exception as exc:
        # Уровень резерва 2: правила по ключевым словам -> иначе очередь оператора
        rule_cat, matched = _fallback_rule_classify(mask_res.masked_text)
        fallback_features = matched
        if rule_cat:
            predicted_category = rule_cat
            route_mode = "fallback_rules"
            fallback_basis = f"fallback:rules (ml_error={type(exc).__name__})"
        else:
            predicted_category = None
            route_mode = "fallback_operator"
            fallback_basis = f"fallback:operator_queue (ml_error={type(exc).__name__})"

    # Приоритет и сквозной SLA (задаются один раз и не сбрасываются)
    impact, urgency = _resolve_impact_urgency(
        predicted_category, client_type, explicit_impact, explicit_urgency
    )
    priority_code, priority_label, sla_hours = calculate_priority(impact, urgency)
    warn_at, deadline_at = compute_sla_points(now, sla_hours, demo_sla_seconds)

    req = Request(
        channel=channel,
        client_name=client_name,
        client_type=client_type,
        client_contact=client_contact,
        subject=subject,
        raw_text=raw_text,
        masked_text=mask_res.masked_text,
        impact=impact.value,
        urgency=urgency.value,
        priority_code=priority_code,
        status=RequestStatus.CONFIRMED.value,
        confidence=confidence,
        route_mode=route_mode,
        ml_suggested_category=predicted_category,
        possible_duplicates_json=json.dumps(duplicates, ensure_ascii=False),
        sla_started_at=now,
        sla_warn_at=warn_at,
        sla_deadline_at=deadline_at,
    )
    db.add(req)
    db.flush()
    req.public_number = f"RF-{now.year}-{req.id:04d}"

    # Т8: запись о регистрации и маскировании ПД
    _log_decision(
        db,
        req.id,
        "service",
        "requestflow-core",
        "registered_and_masked",
        f"rule:priority_matrix_{priority_code}",
        {
            "channel": channel,
            "client_type": client_type,
            "priority": priority_code,
            "priority_label": priority_label,
            "pii_masked_counts": mask_res.found_types,
            "possible_duplicates": duplicates,
            "sla_deadline_at": deadline_at.isoformat(),
        },
    )

    # Т8: запись о классификации (штатной или резервной)
    if clf_res is not None:
        _log_decision(
            db,
            req.id,
            "service",
            "requestflow-ml",
            "classified",
            f"model:{clf_res.model_version}",
            {
                "predicted_category": clf_res.category,
                "route_mode": clf_res.route_mode,
                "thresholds": {"low": clf_res.low_threshold, "high": clf_res.high_threshold},
                "top_features": clf_res.top_features,
                "probabilities": clf_res.probabilities,
            },
            confidence=clf_res.confidence,
        )
    else:
        _log_decision(
            db,
            req.id,
            "service",
            "requestflow-fallback",
            "fallback_classified",
            fallback_basis or "fallback:unknown",
            {
                "predicted_category": predicted_category,
                "route_mode": route_mode,
                "matched_keywords": fallback_features,
            },
        )

    # Развилка Т4 -> Т3 -> назначение
    if route_mode in ("auto", "fallback_rules") and predicted_category:
        req.category = predicted_category
        comp = check_completeness(predicted_category, mask_res.masked_text)
        req.missing_fields_json = json.dumps(comp.missing_fields, ensure_ascii=False)
        req.clarification_question = comp.clarification_question

        if not comp.is_complete:
            req.status = RequestStatus.WAITING_CLARIFICATION.value
            _log_decision(
                db,
                req.id,
                "service",
                "requestflow-completeness",
                "clarification_requested",
                "rule:completeness_T3",
                {
                    "category": predicted_category,
                    "missing_fields": comp.missing_fields,
                    "question": comp.clarification_question,
                    "sla_reset": False,
                },
            )
        else:
            req.status = RequestStatus.ASSIGNED.value
            req.assignee_group = ROUTING_TABLE[predicted_category]
            _log_decision(
                db,
                req.id,
                "service",
                "requestflow-router",
                "auto_assigned",
                f"rule:routing_{predicted_category}",
                {"assignee_group": req.assignee_group, "category": predicted_category},
                confidence=confidence,
            )
    else:
        # Низкая уверенность или отказ ML+правил -> ручная проверка оператором (Т4)
        req.status = RequestStatus.OPERATOR_REVIEW.value
        req.assignee_group = "Контакт-центр (ручная проверка)"
        _log_decision(
            db,
            req.id,
            "service",
            "requestflow-router",
            "sent_to_operator",
            f"rule:below_high_threshold ({route_mode})",
            {
                "suggested_category": predicted_category,
                "confidence": confidence,
                "note": "Уверенность ниже верхнего порога; после проверки пойдёт сразу на назначение",
            },
            confidence=confidence,
        )

    # Т2: автоподтверждение получения (с уточняющим вопросом, если сработала Т3)
    confirmation = (
        f"Обращение зарегистрировано под номером {req.public_number}. "
        f"Приоритет: {priority_code} ({priority_label}). "
        f"Контрольный срок (UTC): {deadline_at.strftime('%d.%m.%Y %H:%M:%S')}."
    )
    if req.clarification_question:
        confirmation += f" Требуется уточнение: {req.clarification_question}"

    _log_decision(
        db,
        req.id,
        "service",
        "requestflow-core",
        "auto_confirmed",
        "rule:auto_confirm_T2",
        {"message": confirmation},
    )

    db.commit()
    db.refresh(req)
    return req, confirmation


def apply_client_clarification(db: Session, req: Request, extra_text: str) -> Request:
    """Т3: приём уточняющих данных от клиента БЕЗ сброса сквозного таймера SLA."""
    if req.status != RequestStatus.WAITING_CLARIFICATION.value:
        raise ValueError("Обращение сейчас не ожидает уточнения от клиента")

    req.raw_text = f"{req.raw_text}\n[Уточнение клиента]: {extra_text}"
    mask_res = mask_pii(f"{req.subject}. {req.raw_text}")
    req.masked_text = mask_res.masked_text

    comp = check_completeness(req.category or "question", mask_res.masked_text)
    req.missing_fields_json = json.dumps(comp.missing_fields, ensure_ascii=False)
    req.clarification_question = comp.clarification_question

    if comp.is_complete:
        req.status = RequestStatus.ASSIGNED.value
        req.assignee_group = ROUTING_TABLE.get(req.category or "", "Контакт-центр (консультации)")
        _log_decision(
            db,
            req.id,
            "service",
            "requestflow-completeness",
            "clarification_accepted_and_assigned",
            "rule:completeness_T3_passed",
            {
                "assignee_group": req.assignee_group,
                "pii_masked_counts": mask_res.found_types,
                "sla_reset": False,
            },
        )
    else:
        _log_decision(
            db,
            req.id,
            "service",
            "requestflow-completeness",
            "clarification_still_incomplete",
            "rule:completeness_T3_retry",
            {"missing_fields": comp.missing_fields, "question": comp.clarification_question},
        )

    db.commit()
    db.refresh(req)
    return req


def confirm_by_operator(
    db: Session,
    req: Request,
    category: RequestCategory,
    actor_id: str,
    comment: str = "",
) -> Request:
    """Т4 (из 3.1): после ручной проверки оператором поток идёт СРАЗУ на назначение без повторного вызова ML."""
    if req.status != RequestStatus.OPERATOR_REVIEW.value:
        raise ValueError("Обращение не находится на проверке у оператора")

    req.category = category.value
    req.route_mode = "manual_operator"

    # После подтверждения категории оператором проверяем полноту (Т3) и сразу назначаем, НЕ вызывая классификатор повторно
    comp = check_completeness(category.value, req.masked_text or "")
    req.missing_fields_json = json.dumps(comp.missing_fields, ensure_ascii=False)
    req.clarification_question = comp.clarification_question

    if not comp.is_complete:
        req.status = RequestStatus.WAITING_CLARIFICATION.value
        next_action = "waiting_clarification"
    else:
        req.status = RequestStatus.ASSIGNED.value
        req.assignee_group = ROUTING_TABLE[category.value]
        next_action = "assigned_directly"

    _log_decision(
        db,
        req.id,
        "human",
        actor_id,
        "operator_confirmed",
        "manual:operator_review_T4",
        {
            "chosen_category": category.value,
            "chosen_label": CATEGORY_LABELS[category],
            "ml_suggested_was": req.ml_suggested_category,
            "next_step": next_action,
            "assignee_group": req.assignee_group,
            "reclassified_by_ml": False,
            "comment": comment,
        },
    )
    db.commit()
    db.refresh(req)
    return req