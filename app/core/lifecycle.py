from enum import Enum


class RequestCategory(str, Enum):
    """5 видов письменных обращений (табл. 1.1)."""
    QUESTION = "question"                  # Вопрос / консультация
    SERVICE_REQUEST = "service_request"    # Заявка на услугу
    TECH_ISSUE = "tech_issue"              # Техническая проблема
    COMPLAINT = "complaint"                # Жалоба
    SUGGESTION = "suggestion"              # Предложение / отзыв


CATEGORY_LABELS = {
    RequestCategory.QUESTION: "Вопрос / консультация",
    RequestCategory.SERVICE_REQUEST: "Заявка на услугу",
    RequestCategory.TECH_ISSUE: "Техническая проблема",
    RequestCategory.COMPLAINT: "Жалоба",
    RequestCategory.SUGGESTION: "Предложение / отзыв",
}


class RequestStatus(str, Enum):
    """Статусы по 9 этапам жизненного цикла (табл. 1.2)."""
    REGISTERED = "registered"                        # 1. Регистрация
    CONFIRMED = "confirmed"                          # 2. Подтверждение получения
    WAITING_CLARIFICATION = "waiting_clarification"  # 3. Уточнение неполных данных (Т3)
    OPERATOR_REVIEW = "operator_review"              # 4. Ручная проверка оператором (Т4)
    CLASSIFIED = "classified"                        # 4. Классифицировано
    ASSIGNED = "assigned"                            # 5. Назначено исполнителю
    IN_PROGRESS = "in_progress"                      # 6. В исполнении
    RESPONDED = "responded"                          # 7. Ответ отправлен клиенту
    CLOSED = "closed"                                # 8. Закрыто
    REOPENED = "reopened"                            # 9. Повторное рассмотрение


STATUS_LABELS = {
    RequestStatus.REGISTERED: "Зарегистрировано",
    RequestStatus.CONFIRMED: "Подтверждено получение",
    RequestStatus.WAITING_CLARIFICATION: "Ожидает уточнения клиента",
    RequestStatus.OPERATOR_REVIEW: "На проверке у оператора",
    RequestStatus.CLASSIFIED: "Классифицировано",
    RequestStatus.ASSIGNED: "Назначено исполнителю",
    RequestStatus.IN_PROGRESS: "В работе",
    RequestStatus.RESPONDED: "Ответ отправлен клиенту",
    RequestStatus.CLOSED: "Закрыто",
    RequestStatus.REOPENED: "Переоткрыто (повторное рассмотрение)",
}


ALLOWED_TRANSITIONS: dict[RequestStatus, set[RequestStatus]] = {
    RequestStatus.REGISTERED: {RequestStatus.CONFIRMED},
    RequestStatus.CONFIRMED: {
        RequestStatus.WAITING_CLARIFICATION,
        RequestStatus.OPERATOR_REVIEW,
        RequestStatus.CLASSIFIED,
        RequestStatus.ASSIGNED,
    },
    RequestStatus.WAITING_CLARIFICATION: {
        RequestStatus.CONFIRMED,
        RequestStatus.CLASSIFIED,
        RequestStatus.OPERATOR_REVIEW,
        RequestStatus.CLOSED,
    },
    RequestStatus.OPERATOR_REVIEW: {
        RequestStatus.ASSIGNED,
        RequestStatus.WAITING_CLARIFICATION,
    },
    RequestStatus.CLASSIFIED: {RequestStatus.ASSIGNED, RequestStatus.OPERATOR_REVIEW},
    RequestStatus.ASSIGNED: {
        RequestStatus.IN_PROGRESS,
        RequestStatus.OPERATOR_REVIEW,
    },
    RequestStatus.IN_PROGRESS: {
        RequestStatus.RESPONDED,
        RequestStatus.ASSIGNED,         # повторная маршрутизация (Т5)
        RequestStatus.OPERATOR_REVIEW,
    },
    RequestStatus.RESPONDED: {RequestStatus.CLOSED, RequestStatus.REOPENED},
    RequestStatus.CLOSED: {RequestStatus.REOPENED},
    RequestStatus.REOPENED: {RequestStatus.ASSIGNED, RequestStatus.IN_PROGRESS},
}


class Level(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"



PRIORITY_MATRIX: dict[tuple[Level, Level], tuple[str, str, int]] = {
    (Level.HIGH, Level.HIGH): ("P1", "Критический", 2),
    (Level.HIGH, Level.MEDIUM): ("P2", "Высокий", 4),
    (Level.MEDIUM, Level.HIGH): ("P2", "Высокий", 4),
    (Level.HIGH, Level.LOW): ("P3", "Средний", 24),
    (Level.MEDIUM, Level.MEDIUM): ("P3", "Средний", 24),
    (Level.LOW, Level.HIGH): ("P3", "Средний", 24),
    (Level.MEDIUM, Level.LOW): ("P4", "Низкий", 72),
    (Level.LOW, Level.MEDIUM): ("P4", "Низкий", 72),
    (Level.LOW, Level.LOW): ("P5", "Минимальный", 120),
}


def calculate_priority(impact: Level, urgency: Level) -> tuple[str, str, int]:
    return PRIORITY_MATRIX[(impact, urgency)]