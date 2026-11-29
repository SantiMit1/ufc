"""`ufc web` — serve the FastAPI backend and the built React frontend."""
from __future__ import annotations

import os
import sys

from cli._common import resolve_paths
from config import BASE_DIR


def handle_web(args) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "error: las dependencias web no están instaladas.\n"
            '  Instálalas con: pip install -e ".[web]"',
            file=sys.stderr,
        )
        return 1

    fights, cache, _, model, features = resolve_paths(args)
    os.environ["UFC_WEB_FIGHTS_PATH"] = str(fights)
    os.environ["UFC_WEB_CACHE_PATH"] = str(cache)
    os.environ["UFC_WEB_MODEL_PATH"] = str(model)
    os.environ["UFC_WEB_FEATURES_PATH"] = str(features)

    dist = BASE_DIR / "frontend" / "dist"
    if not dist.exists():
        print(
            "warning: frontend sin compilar (falta frontend/dist).\n"
            "  Para producción/local: cd frontend && pnpm install && pnpm run build\n"
            "  Para desarrollo: ufc web + (en otra terminal) cd frontend && pnpm run dev",
            file=sys.stderr,
        )

    host = args.host
    port = args.port
    display_host = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
    print(f"[web] arrancando en http://{display_host}:{port}  (API docs en /docs)")
    uvicorn.run(
        "web.app:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level="info",
    )
    return 0
