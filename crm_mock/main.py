from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="External CRM / Service Desk Mock")

CRM_TICKETS: dict[str, dict] = {}
WEBHOOK_EVENTS: list[dict] = []


class WebhookPayload(BaseModel):
    event: str
    public_number: str
    channel: str
    client_name: str
    client_type: str
    subject: str
    category: str | None = None
    priority_code: str
    status: str
    assignee_group: str | None = None
    sla_status: str = "ok"
    reassign_count: int = 0


@app.post("/webhooks/requestflow")
def receive_webhook(payload: WebhookPayload):
    """Приём событий от надстройки RequestFlow и синхронизация карточки в CRM."""
    now = datetime.now(timezone.utc).isoformat()
    record = payload.model_dump()
    record["synced_at"] = now

    CRM_TICKETS[payload.public_number] = record
    WEBHOOK_EVENTS.insert(0, {"received_at": now, "event": payload.event, "public_number": payload.public_number, "status": payload.status})
    del WEBHOOK_EVENTS[50:]

    return {"crm_status": "synced", "external_id": f"CRM-{payload.public_number}", "total_tickets": len(CRM_TICKETS)}


@app.get("/api/tickets")
def list_tickets():
    return {"total": len(CRM_TICKETS), "tickets": list(CRM_TICKETS.values()), "recent_events": WEBHOOK_EVENTS[:15]}


@app.get("/", response_class=HTMLResponse)
def crm_dashboard():
    rows = "".join(
        f"<tr><td><b>CRM-{t['public_number']}</b></td><td>{t['subject']}</td>"
        f"<td>{t['category'] or '—'}</td><td>{t['priority_code']}</td>"
        f"<td>{t['status']}</td><td>{t['assignee_group'] or '—'}</td><td>{t['synced_at'][:19]}</td></tr>"
        for t in CRM_TICKETS.values()
    ) or "<tr><td colspan='7'>Синхронизированных карточек пока нет</td></tr>"
    return f"""
    <html><head><meta charset='utf-8'><title>Имитатор внешней CRM</title>
    <style>body{{font-family:system-ui,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px}}
    table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{border-bottom:1px solid #ddd;padding:8px;text-align:left}}</style>
    </head><body>
    <h2>Имитатор действующей учётной системы (CRM / Service Desk)</h2>
    <p>Получает события от независимой надстройки <b>RequestFlow</b> по REST API / Webhook. Обновите страницу после создания обращения.</p>
    <table><thead><tr><th>Внешний ID</th><th>Тема</th><th>Категория</th><th>Приоритет</th><th>Статус</th><th>Группа</th><th>Синхронизировано</th></tr></thead>
    <tbody>{rows}</tbody></table></body></html>
    """