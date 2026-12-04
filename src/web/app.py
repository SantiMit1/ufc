"""FastAPI application for the UFC predictor web UI."""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

try:
    from config import (
        BASE_DIR,
        FEATURE_COLS_PATH,
        FIGHTERS_CACHE_PATH,
        FIGHTS_PATH,
        MODEL_PATH,
        WEIGHT_CLASSES,
    )
except ImportError:  # running with `uvicorn web.app:app` without an editable install
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import (
        BASE_DIR,
        FEATURE_COLS_PATH,
        FIGHTERS_CACHE_PATH,
        FIGHTS_PATH,
        MODEL_PATH,
        WEIGHT_CLASSES,
    )

from web.service import ConflictError, NotFoundError, PredictorService, ValidationError

FRONTEND_DIST = Path(BASE_DIR) / "frontend" / "dist"


class FightRequest(BaseModel):
    fighter_a: str = Field(min_length=1)
    fighter_b: str = Field(min_length=1)
    weight_class: str = "Lightweight"
    rounds: int = 3
    ignore_age: bool = False
    explain: bool = False


def _path_from_env(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value) if value else Path(default)


def create_app(service: PredictorService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = app.state.service
        if not svc.loaded:
            try:
                await run_in_threadpool(svc.load)
            except Exception as exc:
                svc.load_error = str(exc)
                print(f"[web] error al cargar datos/modelo: {exc}", file=sys.stderr)
                print(
                    "  Comprueba data/fights.json, data/fighters_cache.json y "
                    "models/ufc_stacking_ensemble*.pkl; entrena con: ufc train",
                    file=sys.stderr,
                )
        yield

    app = FastAPI(
        title="UFC Predictor",
        description="Predicciones, rankings Elo e historial de eventos del modelo UFC.",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.service = service or PredictorService(
        fights_path=_path_from_env("UFC_WEB_FIGHTS_PATH", FIGHTS_PATH),
        cache_path=_path_from_env("UFC_WEB_CACHE_PATH", FIGHTERS_CACHE_PATH),
        model_path=_path_from_env("UFC_WEB_MODEL_PATH", MODEL_PATH),
        features_path=_path_from_env("UFC_WEB_FEATURES_PATH", FEATURE_COLS_PATH),
        upcoming_path=_path_from_env(
            "UFC_WEB_UPCOMING_PATH", FIGHTS_PATH.parent / "upcoming_event.json"
        ),
    )

    @app.middleware("http")
    async def require_loaded(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/") and path != "/api/health":
            svc = request.app.state.service
            if not svc.loaded:
                detail = "Servicio no disponible"
                if svc.load_error:
                    detail += f": {svc.load_error}"
                return JSONResponse(status_code=503, content={"detail": detail})
        return await call_next(request)

    @app.exception_handler(NotFoundError)
    async def not_found_handler(request: Request, exc: NotFoundError):
        return JSONResponse(
            status_code=404,
            content={"detail": exc.message, "suggestions": exc.suggestions},
        )

    @app.exception_handler(ValidationError)
    async def validation_handler(request: Request, exc: ValidationError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def conflict_handler(request: Request, exc: ConflictError):
        return JSONResponse(
            status_code=409,
            content={"detail": exc.message, "matches": exc.matches},
        )

    @app.get("/api/health")
    def health(request: Request):
        svc = request.app.state.service
        return JSONResponse(
            status_code=200 if svc.loaded else 503,
            content=svc.health(),
        )

    @app.get("/api/fighters")
    def fighters(
        request: Request,
        q: str = "",
        limit: int = Query(default=20, ge=1, le=50),
    ):
        return {"items": request.app.state.service.search_fighters(q, limit)}

    @app.get("/api/weight-classes")
    def weight_classes():
        return {"weight_classes": WEIGHT_CLASSES}

    @app.post("/api/predict/fight")
    def predict_fight(payload: FightRequest, request: Request):
        return request.app.state.service.predict_fight(
            payload.fighter_a,
            payload.fighter_b,
            payload.weight_class,
            rounds=payload.rounds,
            ignore_age=payload.ignore_age,
            explain=payload.explain,
        )

    @app.get("/api/events")
    def events(
        request: Request,
        q: str = "",
        limit: int = Query(default=100, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
    ):
        return request.app.state.service.list_events(q, limit, offset, history=False)

    @app.get("/api/events/history")
    def event_history(
        request: Request,
        q: str = "",
        limit: int = Query(default=100, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
    ):
        return request.app.state.service.list_events(q, limit, offset, history=True)

    @app.get("/api/events/history/detail")
    def event_history_detail(
        request: Request,
        event: str = Query(min_length=1),
        date: str | None = None,
    ):
        return request.app.state.service.predict_event(event, date, exact=True)

    @app.get("/api/predict/event")
    def predict_event(
        request: Request,
        name: str = Query(min_length=1),
        date: str | None = None,
        exact: bool = False,
    ):
        return request.app.state.service.predict_event(name, date, exact=exact)

    @app.get("/api/events/next")
    def next_event(request: Request):
        return request.app.state.service.next_event()

    @app.get("/api/rankings")
    def rankings(
        request: Request,
        gender: str = "all",
        window: str = "2",
        min_fights: int = Query(default=3, ge=1, le=50),
    ):
        return request.app.state.service.rankings(gender=gender, window=window, min_fights=min_fights)

    @app.get("/api/fighter")
    def fighter(request: Request, name: str = Query(min_length=1)):
        return request.app.state.service.fighter_profile(name)

    @app.get("/api/model")
    def model_info(request: Request):
        return request.app.state.service.model_info()

    @app.get("/api/model/feature-importance")
    def feature_importance(request: Request):
        path = request.app.state.service.feature_importance_path()
        if path is None:
            return JSONResponse(status_code=404, content={"detail": "Gráfico no disponible"})
        return FileResponse(path, media_type="image/png")

    if FRONTEND_DIST.exists():
        assets = FRONTEND_DIST / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Ruta no encontrada"})
        if full_path in ("docs", "redoc", "openapi.json"):
            return JSONResponse(status_code=404, content={"detail": "No encontrado"})
        if full_path:
            dist_root = FRONTEND_DIST.resolve()
            candidate = (FRONTEND_DIST / full_path).resolve()
            if candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(candidate)
        index = FRONTEND_DIST / "index.html"
        if index.exists():
            return FileResponse(index)
        return HTMLResponse(
            "<html><body style='font-family:sans-serif;padding:2rem'>"
            "<h1>UFC Predictor API</h1>"
            "<p>El frontend no está compilado. Ejecuta:</p>"
            "<pre>cd frontend\npnpm install\npnpm run build</pre>"
            "<p>O usa el servidor de desarrollo: <code>pnpm run dev</code> y abre "
            "<a href='http://localhost:5173'>http://localhost:5173</a>.</p>"
            "</body></html>",
            status_code=200,
        )

    return app


app = create_app()
