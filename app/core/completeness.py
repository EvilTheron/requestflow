import re
from dataclasses import dataclass
from difflib import SequenceMatcher


REQUIRED_FIELDS_BY_CATEGORY: dict[str, list[str]] = {
    "question": ["detailed_description"],
    "service_request": ["contract_number", "detailed_description"],
    "tech_issue": ["contract_number", "error_details", "incident_date"],
    "complaint": ["contract_number", "incident_date", "amount_or_facts"],
    "suggestion": ["detailed_description"],
}

FIELD_QUESTIONS: dict[str, str] = {
    "contract_number": "укажите номер договора или лицевого счёта",
    "incident_date": "уточните дату (или примерное время) возникновения ситуации",
    "error_details": "опишите текст/код ошибки или на каком шаге возникает сбой",
    "amount_or_facts": "уточните спорную сумму или конкретные факты по претензии",
    "detailed_description": "опишите ваш вопрос подробнее (от нескольких слов)",
}

DATE_RE = re.compile(
    r"(?i)(\b\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?\b|вчера|сегодня|позавчера|на\s+прошлой\s+неделе|недел[юи]\s+назад)"
)
ERROR_RE = re.compile(
    r"(?i)(ошибк|код\s*\d{3}|сбой|не\s+работа|не\s+загружа|вылета|завис|таймаут|не\s+приход|пустой\s+экран|не\s+могу\s+войти)"
)
AMOUNT_OR_FACTS_RE = re.compile(
    r"(?i)(\d+[\s,.]?\d*\s*(?:руб|byn|р\.|коп)|двойн|списа|пен[яи]|груб|просроч|нарушен|отключ|компенсац|отказ)"
)


@dataclass
class CompletenessResult:
    is_complete: bool
    missing_fields: list[str]
    clarification_question: str | None


def check_completeness(category: str, masked_text: str) -> CompletenessResult:
    """Т3: проверяет наличие обязательных сведений по виду обращения на маскированном тексте."""
    required = REQUIRED_FIELDS_BY_CATEGORY.get(category, ["detailed_description"])
    missing: list[str] = []

    for field in required:
        if field == "contract_number":
            if "[ДОГОВОР]" not in masked_text and "[СЧЁТ]" not in masked_text:
                missing.append(field)
        elif field == "incident_date":
            if not DATE_RE.search(masked_text):
                missing.append(field)
        elif field == "error_details":
            if not ERROR_RE.search(masked_text):
                missing.append(field)
        elif field == "amount_or_facts":
            if not AMOUNT_OR_FACTS_RE.search(masked_text):
                missing.append(field)
        elif field == "detailed_description":
            if len(masked_text.strip()) < 20:
                missing.append(field)

    if not missing:
        return CompletenessResult(is_complete=True, missing_fields=[], clarification_question=None)

    prompts = [FIELD_QUESTIONS[f] for f in missing]
    question = (
        "Для оперативной передачи вашего обращения специалисту, пожалуйста, "
        + "; ".join(prompts)
        + "."
    )
    return CompletenessResult(is_complete=False, missing_fields=missing, clarification_question=question)


def find_possible_duplicates(
    client_contact: str,
    new_text: str,
    existing_open: list[tuple[str, str, str]],
    similarity_threshold: float = 0.62,
) -> list[dict]:
    """Т3: ищет возможные дубли среди открытых обращений клиента БЕЗ автоматического склеивания."""
    matches: list[dict] = []
    norm_new = new_text.lower().strip()
    contact_norm = client_contact.lower().strip()

    for pub_num, other_contact, other_text in existing_open:
        if other_contact.lower().strip() != contact_norm:
            continue
        ratio = round(SequenceMatcher(None, norm_new, (other_text or "").lower().strip()).ratio(), 3)
        if ratio >= similarity_threshold:
            matches.append({"public_number": pub_num, "similarity": ratio})

    matches.sort(key=lambda x: x["similarity"], reverse=True)
    return matches[:3]