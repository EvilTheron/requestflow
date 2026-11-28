import json
from sqlalchemy.orm import Session

from app.core.classifier import ClassificationResult, classifier
from app.core.completeness import FIELD_QUESTIONS, check_completeness, find_possible_duplicates
from app.core.lifecycle import (
    CATEGORY_LABELS,
    Level,
    RequestCategory,
    RequestStatus,
    calculate_priority,
)
from app.core.llm_client import detect_prompt_injection, llm_client
from app.core.pii_masker import mask_pii
from app.core.rules_store import RETURN_REASONS, get_rule
from app.core.sla_scheduler import compute_sla_points
from app.db.models import DecisionLog, LlmMetric, Request, VerifiedCorrection, utcnow
from app.core.crm_client import sync_request_to_crm

CATEGORY_DEFAULT_IMPACT_URGENCY: dict[str, tuple[Level, Level]] = {
    RequestCategory.COMPLAINT.value: (Level.HIGH, Level.MEDIUM),
    RequestCategory.TECH_ISSUE.value: (Level.MEDIUM, Level.HIGH),
    RequestCategory.SERVICE_REQUEST.value: (Level.MEDIUM, Level.MEDIUM),
    RequestCategory.QUESTION.value: (Level.LOW, Level.MEDIUM),
    RequestCategory.SUGGESTION.value: (Level.LOW, Level.LOW),
}

FALLBACK_KEYWORDS: dict[str, list[str]] = {
    "complaint": ["жалоб", "претенз", "незакон", "требую", "компенсац", "груб", "двойн", "списали"],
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
    """Полный входной конвейер RequestFlow: Т1 -> ПД -> Дубли -> Т4 -> LLM/Т3 -> Т2 -> Т6 -> Т8."""
    now = utcnow()
    thresholds = get_rule(db, "thresholds")
    routing_table = get_rule(db, "routing")
    sla_hours_map = get_rule(db, "sla_hours")
    llm_cfg = get_rule(db, "llm")

    combined_raw = f"{subject}. {raw_text}"
    mask_res = mask_pii(combined_raw)

    open_rows = (
        db.query(Request.public_number, Request.client_contact, Request.masked_text)
        .filter(Request.status != RequestStatus.CLOSED.value)
        .all()
    )
    duplicates = find_possible_duplicates(client_contact, mask_res.masked_text, open_rows)

    clf_res: ClassificationResult | None = None
    fallback_basis: str | None = None
    fallback_features: list[str] = []
    predicted_category: str | None = None
    route_mode = "operator_manual"
    confidence: float | None = None

    try:
        if simulate_ml_failure:
            raise RuntimeError("Имитация недоступности ML-классификатора")
        clf_res = classifier.predict(mask_res.masked_text, thresholds=thresholds)
        predicted_category = clf_res.category
        confidence = clf_res.confidence
        route_mode = clf_res.route_mode
    except Exception as exc:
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

    impact, urgency = _resolve_impact_urgency(
        predicted_category, client_type, explicit_impact, explicit_urgency
    )
    priority_code, priority_label, default_sla_h = calculate_priority(impact, urgency)
    sla_hours = int(sla_hours_map.get(priority_code, default_sla_h))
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
            "sla_hours_applied": sla_hours,
            "pii_masked_counts": mask_res.found_types,
            "possible_duplicates": duplicates,
            "sla_deadline_at": deadline_at.isoformat(),
        },
    )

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

    # Развилка Т4 -> Т3 + отключаемый модуль локальной LLM (резервный уровень 1) -> назначение
    if route_mode in ("auto", "fallback_rules") and predicted_category:
        req.category = predicted_category
        comp = check_completeness(predicted_category, mask_res.masked_text)
        req.missing_fields_json = json.dumps(comp.missing_fields, ensure_ascii=False)
        req.clarification_question = comp.clarification_question

        missing_hints = [FIELD_QUESTIONS[f] for f in comp.missing_fields]
        cat_label = CATEGORY_LABELS.get(RequestCategory(predicted_category), predicted_category)
        llm_res = llm_client.generate_clarification_and_entities(
            masked_text=mask_res.masked_text,
            category_label=cat_label,
            missing_field_hints=missing_hints,
            enabled_override=bool(llm_cfg.get("enabled", True)),
            model_override=str(llm_cfg.get("model", "qwen2.5:3b")),
        )
        req.llm_status = llm_res.status

        db.add(
            LlmMetric(
                request_id=req.id,
                model=llm_res.model,
                task=llm_res.task,
                status=llm_res.status,
                prompt_tokens=llm_res.prompt_tokens,
                completion_tokens=llm_res.completion_tokens,
                total_tokens=llm_res.total_tokens,
                duration_ms=llm_res.duration_ms,
                note=llm_res.error_detail or "ok",
            )
        )

        if llm_res.status == "ok":
            req.llm_entities_json = json.dumps(llm_res.extracted_entities or {}, ensure_ascii=False)
            if not comp.is_complete and llm_res.clarification_question:
                req.clarification_question = llm_res.clarification_question
            _log_decision(
                db,
                req.id,
                "service",
                "requestflow-llm",
                "llm_enriched",
                f"llm:{llm_res.model}",
                {
                    "entities": llm_res.extracted_entities,
                    "used_llm_clarification": not comp.is_complete and bool(llm_res.clarification_question),
                    "prompt_tokens": llm_res.prompt_tokens,
                    "completion_tokens": llm_res.completion_tokens,
                    "total_tokens": llm_res.total_tokens,
                    "duration_ms": llm_res.duration_ms,
                },
            )
        elif llm_res.status == "blocked_injection":
            _log_decision(
                db,
                req.id,
                "service",
                "requestflow-security",
                "llm_injection_blocked",
                "security:prompt_injection_guard",
                {
                    "detail": llm_res.error_detail,
                    "fallback": "templates_and_ml_only",
                },
            )
        else:
            _log_decision(
                db,
                req.id,
                "service",
                "requestflow-fallback",
                "llm_fallback_to_templates",
                f"fallback:llm_{llm_res.status}",
                {
                    "detail": llm_res.error_detail,
                    "duration_ms": llm_res.duration_ms,
                },
            )

        if not comp.is_complete:
            req.status = RequestStatus.WAITING_CLARIFICATION.value
            _log_decision(
                db,
                req.id,
                "service",
                "requestflow-completeness",
                "clarification_requested",
                "rule:completeness_T3" + ("+llm" if llm_res.status == "ok" else "+template"),
                {
                    "category": predicted_category,
                    "missing_fields": comp.missing_fields,
                    "question": req.clarification_question,
                    "sla_reset": False,
                },
            )
        else:
            req.status = RequestStatus.ASSIGNED.value
            req.assignee_group = routing_table[predicted_category]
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
        suspicious = detect_prompt_injection(mask_res.masked_text)
        if suspicious:
            req.llm_status = "blocked_injection"
            db.add(
                LlmMetric(
                    request_id=req.id,
                    model=str(llm_cfg.get("model", "qwen2.5:3b")),
                    task="security_check",
                    status="blocked_injection",
                    note=f"Обнаружена попытка prompt injection: «{suspicious}»",
                )
            )
            _log_decision(
                db,
                req.id,
                "service",
                "requestflow-security",
                "llm_injection_blocked",
                "security:prompt_injection_guard",
                {"detail": f"Обнаружена попытка prompt injection: «{suspicious}»"},
            )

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
    sync_request_to_crm(req, "request.created")
    return req, confirmation


def apply_client_clarification(db: Session, req: Request, extra_text: str) -> Request:
    """Т3: приём уточняющих данных от клиента БЕЗ сброса сквозного таймера SLA."""
    if req.status != RequestStatus.WAITING_CLARIFICATION.value:
        raise ValueError("Обращение сейчас не ожидает уточнения от клиента")

    routing_table = get_rule(db, "routing")
    req.raw_text = f"{req.raw_text}\n[Уточнение клиента]: {extra_text}"
    mask_res = mask_pii(f"{req.subject}. {req.raw_text}")
    req.masked_text = mask_res.masked_text

    comp = check_completeness(req.category or "question", mask_res.masked_text)
    req.missing_fields_json = json.dumps(comp.missing_fields, ensure_ascii=False)
    req.clarification_question = comp.clarification_question

    if comp.is_complete:
        req.status = RequestStatus.ASSIGNED.value
        req.assignee_group = routing_table.get(req.category or "", "Контакт-центр (консультации)")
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
    sync_request_to_crm(req, "request.clarified")
    return req


def confirm_by_operator(
    db: Session,
    req: Request,
    category: RequestCategory,
    actor_id: str,
    comment: str = "",
) -> Request:
    """Т4: подтверждение оператором -> сразу на назначение без повторного вызова ML + запись решения человека в Т5."""
    if req.status != RequestStatus.OPERATOR_REVIEW.value:
        raise ValueError("Обращение не находится на проверке у оператора")

    routing_table = get_rule(db, "routing")
    old_suggested = req.ml_suggested_category
    req.category = category.value
    req.route_mode = "manual_operator"

    comp = check_completeness(category.value, req.masked_text or "")
    req.missing_fields_json = json.dumps(comp.missing_fields, ensure_ascii=False)
    req.clarification_question = comp.clarification_question

    if not comp.is_complete:
        req.status = RequestStatus.WAITING_CLARIFICATION.value
        next_action = "waiting_clarification"
    else:
        req.status = RequestStatus.ASSIGNED.value
        req.assignee_group = routing_table[category.value]
        next_action = "assigned_directly"

    db.add(
        VerifiedCorrection(
            request_id=req.id,
            source="operator_override",
            actor_id=actor_id,
            reason_code="operator_verification",
            reason_label="Ручная разметка оператором (низкая уверенность модели)",
            old_category=old_suggested,
            correct_category=category.value,
            subject=req.subject,
            masked_text=req.masked_text or "",
        )
    )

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
            "ml_suggested_was": old_suggested,
            "next_step": next_action,
            "assignee_group": req.assignee_group,
            "reclassified_by_ml": False,
            "saved_to_training_pool": True,
            "comment": comment,
        },
    )
    db.commit()
    db.refresh(req)
    sync_request_to_crm(req, "request.operator_confirmed")
    return req


def return_by_specialist(
    db: Session,
    req: Request,
    *,
    reason_code: str,
    correct_category: RequestCategory | None,
    actor_id: str,
    comment: str = "",
) -> Request:
    """Т5: структурированный возврат обращения специалистом с обязательной причиной из справочника."""
    if req.status not in (RequestStatus.ASSIGNED.value, RequestStatus.IN_PROGRESS.value):
        raise ValueError("Вернуть обращение можно только из статуса «Назначено» или «В работе»")
    if reason_code not in RETURN_REASONS:
        raise ValueError(f"Неизвестный код причины возврата: {reason_code}")

    routing_table = get_rule(db, "routing")
    reason_label = RETURN_REASONS[reason_code]
    old_category = req.category
    old_group = req.assignee_group
    req.reassign_count += 1
    saved_to_pool = False

    if reason_code in ("wrong_category", "wrong_group"):
        if correct_category is None:
            raise ValueError("Для этой причины обязательно указать корректную категорию обращения")
        req.category = correct_category.value
        req.assignee_group = routing_table[correct_category.value]
        req.status = RequestStatus.ASSIGNED.value

        db.add(
            VerifiedCorrection(
                request_id=req.id,
                source="specialist_return",
                actor_id=actor_id,
                reason_code=reason_code,
                reason_label=reason_label,
                old_category=old_category,
                correct_category=correct_category.value,
                subject=req.subject,
                masked_text=req.masked_text or "",
            )
        )
        saved_to_pool = True

    elif reason_code == "insufficient_data":
        req.status = RequestStatus.WAITING_CLARIFICATION.value
        req.clarification_question = (
            comment.strip()
            if comment.strip()
            else "Специалист запросил дополнительные сведения по вашему обращению."
        )

    elif reason_code == "priority_mismatch":
        upgrade = {"P5": "P4", "P4": "P3", "P3": "P2", "P2": "P1", "P1": "P1"}
        req.priority_code = upgrade.get(req.priority_code, "P2")

    elif reason_code == "suspected_duplicate":
        req.status = RequestStatus.OPERATOR_REVIEW.value
        req.assignee_group = "Контакт-центр (проверка дубля)"

    _log_decision(
        db,
        req.id,
        "human",
        actor_id,
        "specialist_returned",
        f"manual:return_T5:{reason_code}",
        {
            "reason_code": reason_code,
            "reason_label": reason_label,
            "old_category": old_category,
            "new_category": req.category,
            "old_group": old_group,
            "new_group": req.assignee_group,
            "reassign_count": req.reassign_count,
            "saved_to_training_pool": saved_to_pool,
            "sla_reset": False,
            "comment": comment,
        },
    )
    db.commit()
    db.refresh(req)
    sync_request_to_crm(req, "request.specialist_returned")
    return req