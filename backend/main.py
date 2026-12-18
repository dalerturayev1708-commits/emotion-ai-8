"""EMOTION AI 8 - FastAPI backend.

Run (from the backend/ folder):
    uvicorn main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow C++ info spam
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from api import live_routes, model_routes, reaction_routes, system_routes, training_routes  # noqa: E402
from dataset.scanner import scanner  # noqa: E402
from detection.predictor import predictor  # noqa: E402
from utils.config import FRONTEND_DIST, ensure_dirs  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_dirs()
    # Load TensorFlow + the model in the background so the API answers immediately.
    threading.Thread(target=predictor.load, name="model-load", daemon=True).start()
    # Re-scan on start-up so photos added while the server was off are picked up.
    scanner.start_scan()
    yield


app = FastAPI(title="EMOTION AI 8", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# The dataset is private: there is deliberately no route that serves photos or dataset statistics (see api/public.py).
for r in (system_routes, training_routes, model_routes, live_routes, reaction_routes):
    app.include_router(r.router)

# Serve the production build of the dashboard if it exists (npm run build).
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.split("/", 1)[0] in ("api", "ws"):
            raise HTTPException(404, "Not found")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and FRONTEND_DIST.resolve() in candidate.parents and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
