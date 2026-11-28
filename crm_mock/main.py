from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="External CRM / Service Desk Mock")

CRM_TICKETS: dict[str, dict] = {}
WEBHOOK_EVENTS: list[dict] = []

CATEGORY_RU = {
    "question": "Вопрос / консультация",
    "service_request": "Заявка на услугу",
    "tech_issue": "Техническая проблема",
    "complaint": "Жалоба / претензия",
    "suggestion": "Предложение / отзыв",
}
STATUS_RU = {
    "confirmed": "Подтверждено",
    "waiting_clarification": "Ожидает уточнения (Т3)",
    "operator_review": "Проверка оператором (Т4)",
    "assigned": "Назначено исполнителю",
    "in_progress": "В работе",
    "closed": "Закрыто",
}
CHANNEL_RU = {
    "web": "Веб-форма",
    "email": "Эл. почта",
    "telegram": "Мессенджер",
    "mobile_app": "Мобильное прил.",
}
EVENT_RU = {
    "request.created": "Создание карточки",
    "request.clarified": "Получено уточнение клиента",
    "request.operator_confirmed": "Подтверждено оператором",
    "request.specialist_returned": "Возврат специалистом",
}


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
    WEBHOOK_EVENTS.insert(
        0,
        {
            "received_at": now,
            "event": payload.event,
            "public_number": payload.public_number,
            "status": payload.status,
        },
    )
    del WEBHOOK_EVENTS[50:]

    return {
        "crm_status": "synced",
        "external_id": f"CRM-{payload.public_number}",
        "total_tickets": len(CRM_TICKETS),
    }


@app.get("/api/tickets")
def list_tickets():
    return {
        "total": len(CRM_TICKETS),
        "tickets": list(CRM_TICKETS.values()),
        "recent_events": WEBHOOK_EVENTS[:15],
    }


@app.get("/", response_class=HTMLResponse)
def crm_dashboard():
    tickets = list(CRM_TICKETS.values())
    assigned_cnt = sum(1 for t in tickets if t["status"] == "assigned")
    rows = "".join(
        f"<tr>"
        f"<td><b>CRM-{t['public_number']}</b><br><span class='sub'>{CHANNEL_RU.get(t['channel'], t['channel'])}</span></td>"
        f"<td><b>{t['subject']}</b><br><span class='sub'>{t['client_name']}</span></td>"
        f"<td>{CATEGORY_RU.get(t['category'] or '', 'На проверке')}</td>"
        f"<td><span class='badge {'err' if t['priority_code'] in ('P1','P2') else 'blue'}'>{t['priority_code']}</span></td>"
        f"<td><span class='badge ok'>{STATUS_RU.get(t['status'], t['status'])}</span></td>"
        f"<td>{t['assignee_group'] or '—'}</td>"
        f"<td class='sub'>{t['synced_at'].replace('T', ' ')[:19]}</td>"
        f"</tr>"
        for t in reversed(tickets)
    ) or "<tr><td colspan='7' class='sub'>Синхронизированных карточек пока нет — создайте обращение в RequestFlow.</td></tr>"

    ev_rows = "".join(
        f"<tr><td class='sub'>{e['received_at'].replace('T', ' ')[:19]}</td>"
        f"<td><b>{EVENT_RU.get(e['event'], e['event'])}</b></td>"
        f"<td>CRM-{e['public_number']}</td>"
        f"<td>{STATUS_RU.get(e['status'], e['status'])}</td></tr>"
        for e in WEBHOOK_EVENTS[:8]
    ) or "<tr><td colspan='4' class='sub'>Входящих webhook-событий пока не было.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>Внешняя CRM — синхронизация с RequestFlow</title>
<style>
  body{{font-family:"Segoe UI",system-ui,sans-serif;margin:0;background:#f1f5f9;color:#0f172a}}
  .top{{background:linear-gradient(135deg,#1e293b,#334155);color:#fff;padding:16px 24px}}
  .top-in{{max-width:1180px;margin:0 auto;display:flex;justify-content:space-between;align-items:center}}
  .top h1{{margin:0;font-size:18px}} .top p{{margin:3px 0 0;font-size:12px;color:#cbd5e1}}
  .wrap{{max-width:1180px;margin:18px auto;padding:0 20px}}
  .kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:16px}}
  .kpi{{background:#fff;border:1px solid #e2e8f0;border-top:3px solid #334155;border-radius:10px;padding:14px 16px}}
  .kpi b{{font-size:22px;display:block;margin-top:4px}} .kpi span{{font-size:12px;color:#64748b}}
  .card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px 20px;margin-bottom:16px}}
  .card h3{{margin:0 0 12px;font-size:15px}}
  table{{width:100%;border-collapse:collapse;font-size:13px}}
  th{{background:#f8fafc;color:#475569;font-size:11px;text-transform:uppercase;padding:9px;border-bottom:2px solid #e2e8f0;text-align:left}}
  td{{border-bottom:1px solid #f1f5f9;padding:9px;vertical-align:top}}
  .sub{{font-size:12px;color:#64748b}}
  .badge{{padding:3px 9px;border-radius:999px;font-size:11px;font-weight:600;display:inline-block}}
  .ok{{background:#dcfce7;color:#166534}} .blue{{background:#dbeafe;color:#1e40af}} .err{{background:#fee2e2;color:#991b1b}}
</style></head>
<body>
  <div class="top"><div class="top-in">
    <div><h1>Имитатор действующей учётной системы (CRM / Service Desk)</h1>
    <p>Внешний контур • Приём карточек от независимой надстройки RequestFlow по REST API / Webhook</p></div>
    <span class="badge ok">Webhook активен (:8001)</span>
  </div></div>
  <div class="wrap">
    <div class="kpis">
      <div class="kpi"><span>Синхронизированных карточек</span><b>{len(tickets)}</b></div>
      <div class="kpi"><span>Передано в профильные группы</span><b>{assigned_cnt}</b></div>
      <div class="kpi"><span>Получено webhook-событий</span><b>{len(WEBHOOK_EVENTS)}</b></div>
    </div>
    <div class="card">
      <h3>Реестр карточек во внешней CRM</h3>
      <table><thead><tr><th>Внешний ID</th><th>Обращение / Клиент</th><th>Категория</th><th>Приоритет</th><th>Статус</th><th>Профильная группа</th><th>Синхронизация (UTC)</th></tr></thead>
      <tbody>{rows}</tbody></table>
    </div>
    <div class="card">
      <h3>Последние входящие события синхронизации (Webhook)</h3>
      <table><thead><tr><th>Время (UTC)</th><th>Событие RequestFlow</th><th>Карточка CRM</th><th>Итоговый статус</th></tr></thead>
      <tbody>{ev_rows}</tbody></table>
    </div>
  </div>
</body></html>"""