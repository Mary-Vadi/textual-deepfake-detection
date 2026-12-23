"""HTTP service. Run with ``textsleuth serve`` or ``uvicorn textsleuth.api:app``."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
 
from textsleuth import __version__
from textsleuth.meta import MetaAgent
from textsleuth.narrator import OpenAICompatibleNarrator

STATIC = Path(__file__).parent / "static"
MAX_CHARS = 20_000


class AnalyseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    scan_segments: bool = True


def create_app(detector: MetaAgent | None = None, models_dir: str | None = None) -> FastAPI:
    state: dict = {"detector": detector, "error": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["detector"] is None:
            path = models_dir or os.getenv("TEXTSLEUTH_MODELS_DIR", "models")
            try:
                state["detector"] = MetaAgent.load(
                    path, narrator=OpenAICompatibleNarrator.from_env()
                )
            except FileNotFoundError:
                state["error"] = f"no trained models in '{path}'; run `textsleuth train` first"
        yield

    app = FastAPI(title="TextSleuth", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health():
        d = state["detector"]
        return {
            "status": "ok" if d else "not_ready",
            "version": __version__,
            "agents": [a.name for a in d.agents] if d else [],
            "error": state["error"],
        }

    @app.post("/analyse")
    def analyse(req: AnalyseRequest):
        d = state["detector"]
        if d is None:
            raise HTTPException(503, state["error"] or "detector not loaded")
        t0 = time.perf_counter()
        report = d.analyse(req.text, scan_segments=req.scan_segments)
        out = report.to_dict()
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
        return out

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
