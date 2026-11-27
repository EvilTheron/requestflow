from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.api.requests import router as requests_router
from app.config import settings
from app.core.sla_scheduler import start_sla_scheduler, stop_sla_scheduler
from app.db.database import Base, engine
from app.core.classifier import classifier

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    classifier.load_or_train()
    start_sla_scheduler()
    yield
    stop_sla_scheduler()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(requests_router)


@app.get("/", response_class=HTMLResponse)
def index(request: FastAPIRequest):
    return templates.TemplateResponse(request=request, name="index.html")