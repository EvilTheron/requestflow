from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.api.admin import router as admin_router
from app.api.requests import router as requests_router
from app.config import settings
from app.core.classifier import classifier
from app.core.rules_store import ensure_default_rules
from app.core.sla_scheduler import start_sla_scheduler, stop_sla_scheduler
from app.db.database import Base, SessionLocal, engine
from app.api.auth import router as auth_router

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        ensure_default_rules(db)
    finally:
        db.close()
    classifier.load_or_train()
    start_sla_scheduler()
    yield
    stop_sla_scheduler()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(requests_router)
app.include_router(admin_router)
app.include_router(auth_router)


@app.get("/", response_class=HTMLResponse)
def index(request: FastAPIRequest):
    return templates.TemplateResponse(request=request, name="index.html")