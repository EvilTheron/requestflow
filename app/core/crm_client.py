import httpx

from app.config import settings
from app.db.models import Request


def sync_request_to_crm(req: Request, event_name: str) -> dict:
    """Отправляет вебхук во внешнюю учётную систему (имитатор CRM)."""
    if not settings.crm_mock_url:
        return {"synced": False, "reason": "crm_url_not_configured"}

    payload = {
        "event": event_name,
        "public_number": req.public_number,
        "channel": req.channel,
        "client_name": req.client_name,
        "client_type": req.client_type,
        "subject": req.subject,
        "category": req.category,
        "priority_code": req.priority_code,
        "status": req.status,
        "assignee_group": req.assignee_group,
        "sla_status": req.sla_status,
        "reassign_count": req.reassign_count,
    }
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.post(f"{settings.crm_mock_url.rstrip('/')}/webhooks/requestflow", json=payload)
            resp.raise_for_status()
            return {"synced": True, "response": resp.json()}
    except Exception as exc:
        return {"synced": False, "reason": type(exc).__name__}