import re
from dataclasses import dataclass

PII_PATTERNS: list[tuple[str, re.Pattern, str]] = [
    (
        "email",
        re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"),
        "[EMAIL]",
    ),
    (
        "phone",
        re.compile(r"(?:\+375|\+7|80|8)[\s\-]?\(?\d{2,3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"),
        "[ТЕЛЕФОН]",
    ),
    (
        "iban",
        re.compile(r"\bBY\d{2}[A-Z0-9]{4}\d{4}[A-Z0-9]{16}\b"),
        "[СЧЁТ]",
    ),
    (
        "card",
        re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b"),
        "[КАРТА]",
    ),
    (
        "contract",
        re.compile(
            r"(?i)\b(договор[а-я]*|сч[её]т[а-я]*|полис[а-я]*)\s*(?:№|N|#)?\s*((?=[A-ZА-Я0-9\-/]*\d)[A-ZА-Я0-9][A-ZА-Я0-9\-/]{3,18})\b"
        ),
        r"\1 [ДОГОВОР]",
    ),
    (
        "fio",
        re.compile(r"\b[А-ЯЁ][а-яё]{2,}\s+[А-ЯЁ][а-яё]{2,}\s+[А-ЯЁ][а-яё]{3,}(?:вич|вна|ич|на)\b"),
        "[ФИО]",
    ),
]


@dataclass
class MaskResult:
    masked_text: str
    found_types: dict[str, int]


def mask_pii(text: str) -> MaskResult:
    """Маскирует персональные данные до передачи текста в ML-классификатор или LLM."""
    masked = text
    found: dict[str, int] = {}

    for pii_type, pattern, replacement in PII_PATTERNS:
        masked, count = pattern.subn(replacement, masked)
        if count > 0:
            found[pii_type] = count

    return MaskResult(masked_text=masked, found_types=found)