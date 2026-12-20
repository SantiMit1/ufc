"""FastAPI application for the UFC predictor web UI."""
from __future__ import annotations

import os
import sys
import threading
from datetime import datetime
from pathlib import Path

# Keep one-row inference single-threaded (avoids OpenMP/BLAS CPUs burns).
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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

from web import static_data
from web.errors import (
    ConflictError,
    ModelLoadError,
    NotFoundError,
    ValidationError,
)

FRONTEND_DIST = Path(BASE_DIR) / "frontend" / "dist"

_SPA_CACHE_CONTROL = "public, max-age=0, s-maxage=600, stale-while-revalidate=3600"
_API_CACHE_CONTROL = {
    "/api/weight-classes": "public, max-age=0, s-maxage=86400, stale-while-revalidate=86400",
    "/api/events": "public, max-age=0, s-maxage=300, stale-while-revalidate=3600",
    "/api/events/history": "public, max-age=0, s-maxage=300, stale-while-revalidate=3600",
    "/api/events/history/detail": "public, max-age=0, s-maxage=300, stale-while-revalidate=3600",
    "/api/events/next": "public, max-age=0, s-maxage=300, stale-while-revalidate=3600",
    "/api/predict/event": "public, max-age=0, s-maxage=300, stale-while-revalidate=3600",
    "/api/rankings": "public, max-age=0, s-maxage=600, stale-while-revalidate=3600",
    "/api/model": "public, max-age=0, s-maxage=86400, stale-while-revalidate=604800",
    "/api/model/feature-importance": "public, max-age=0, s-maxage=86400, stale-while-revalidate=604800",
    "/api/fighter": "public, max-age=0, s-maxage=3600, stale-while-revalidate=86400",
    "/api/fighters": "public, max-age=0, s-maxage=3600, stale-while-revalidate=86400",
}


def _cache_control_for(path: str, content_type: str, method: str) -> str | None:
    """Return the Cache-Control policy for a successful response (or None)."""
    if path == "/api/health":
        return "no-store"
    if path.startswith("/api/") or path == "/api":
        if method not in ("GET", "HEAD"):
            return "no-store"
        return _API_CACHE_CONTROL.get(path)
    if method not in ("GET", "HEAD"):
        return None
    if path.startswith("/assets/"):
        return "public, max-age=31536000, immutable"
    mime = content_type.split(";")[0].strip().lower()
    if mime == "text/html":
        return _SPA_CACHE_CONTROL
    return "public, max-age=3600"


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


def ensure_service(request: Request):
    """Return the loaded service, constructing/loading it lazily on first API use."""
    app = request.app
    svc = app.state.service
    if svc is None:
        with app.state.service_lock:
            if app.state.service is None:
                from web.service import PredictorService

                app.state.service = PredictorService(
                    fights_path=_path_from_env("UFC_WEB_FIGHTS_PATH", FIGHTS_PATH),
                    cache_path=_path_from_env("UFC_WEB_CACHE_PATH", FIGHTERS_CACHE_PATH),
                    model_path=_path_from_env("UFC_WEB_MODEL_PATH", MODEL_PATH),
                    features_path=_path_from_env("UFC_WEB_FEATURES_PATH", FEATURE_COLS_PATH),
                    upcoming_path=_path_from_env(
                        "UFC_WEB_UPCOMING_PATH", FIGHTS_PATH.parent / "upcoming_event.json"
                    ),
                )
            svc = app.state.service
    if not svc.loaded:
        try:
            svc.ensure_loaded()
        except Exception:
            pass
    if not svc.loaded:
        detail = "Servicio no disponible"
        if svc.load_error:
            detail += f": {svc.load_error}"
        raise HTTPException(status_code=503, detail=detail)
    return svc


def create_app(service=None) -> FastAPI:
    app = FastAPI(
        title="UFC Predictor",
        description="Predicciones, rankings Elo e historial de eventos del modelo UFC.",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.service = service
    app.state.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    app.state.service_lock = threading.Lock()

    @app.middleware("http")
    async def cache_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        if "cache-control" not in response.headers:
            path = request.url.path
            if response.status_code == 200:
                if request.headers.get("authorization"):
                    policy = None
                else:
                    policy = _cache_control_for(
                        path, response.headers.get("content-type", ""), request.method
                    )
            elif path.startswith("/api/") or path == "/api":
                policy = "no-store"
            else:
                policy = None
            if policy:
                response.headers["Cache-Control"] = policy
        return response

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

    @app.exception_handler(ModelLoadError)
    async def model_load_handler(request: Request, exc: ModelLoadError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/api/health")
    def health(request: Request):
        svc = request.app.state.service
        if svc is None:
            return JSONResponse(
                status_code=200,
                content={
                    "status": "idle",
                    "loaded": False,
                    "warmup_ok": False,
                    "error": None,
                    "fights": 0,
                    "fighters": 0,
                    "events": 0,
                    "model_type": None,
                    "started_at": request.app.state.started_at,
                },
            )
        status_code = 503 if (not svc.loaded and svc.load_error) else 200
        return JSONResponse(status_code=status_code, content=svc.health())

    @app.get("/api/fighters")
    def fighters(
        request: Request,
        q: str = "",
        limit: int = Query(default=20, ge=1, le=50),
    ):
        svc = ensure_service(request)
        return {"items": svc.search_fighters(q, limit)}

    @app.get("/api/weight-classes")
    def weight_classes():
        return {"weight_classes": WEIGHT_CLASSES}

    @app.post("/api/predict/fight")
    def predict_fight(payload: FightRequest, request: Request):
        svc = ensure_service(request)
        return svc.predict_fight(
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
        r = static_data.events_list(q, limit, offset, history=False)
        if r is not None:
            return r
        return ensure_service(request).list_events(q, limit, offset, history=False)

    @app.get("/api/events/history")
    def event_history(
        request: Request,
        q: str = "",
        limit: int = Query(default=100, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
    ):
        r = static_data.events_list(q, limit, offset, history=True)
        if r is not None:
            return r
        return ensure_service(request).list_events(q, limit, offset, history=True)

    @app.get("/api/events/history/detail")
    def event_history_detail(
        request: Request,
        event: str = Query(min_length=1),
        date: str | None = None,
    ):
        return ensure_service(request).predict_event(event, date, exact=True)

    @app.get("/api/predict/event")
    def predict_event(
        request: Request,
        name: str = Query(min_length=1),
        date: str | None = None,
        exact: bool = False,
    ):
        svc = ensure_service(request)
        return svc.predict_event(name, date, exact=exact)

    @app.get("/api/events/next")
    def next_event(request: Request):
        r = static_data.next_event()
        if r is not None:
            return r
        return ensure_service(request).next_event()

    @app.get("/api/rankings")
    def rankings(
        request: Request,
        gender: str = "all",
        window: str = "2",
        min_fights: int = Query(default=3, ge=1, le=50),
    ):
        r = static_data.rankings(gender, window, min_fights)
        if r is not None:
            return r
        return ensure_service(request).rankings(gender=gender, window=window, min_fights=min_fights)

    @app.get("/api/fighter")
    def fighter(request: Request, name: str = Query(min_length=1)):
        svc = ensure_service(request)
        return svc.fighter_profile(name)

    @app.get("/api/model")
    def model_info(request: Request):
        svc = ensure_service(request)
        return svc.model_info()

    @app.get("/api/model/feature-importance")
    def feature_importance(request: Request):
        svc = ensure_service(request)
        path = svc.feature_importance_path()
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
