"""FastAPI app exposing the two-tower retrieval service.

Load the serving bundle once at startup (its directory is taken from the ``TWOTOWER_BUNDLE``
env var, default ``artifacts/serving``). Only the query tower runs online; the item tower is
precomputed into the FAISS index — this is the whole point of the two-tower design.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from twotower.serving.schemas import Item, RecommendRequest, RecommendResponse
from twotower.serving.service import RetrievalService

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = os.environ.get("TWOTOWER_BUNDLE", "artifacts/serving")
    try:
        _state["service"] = RetrievalService(bundle)
    except FileNotFoundError:
        _state["service"] = None  # allow /health to report "not ready" instead of crashing
    yield
    _state.clear()


app = FastAPI(title="Two-Tower Retrieval", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    service = _state.get("service")
    if service is None:
        return {"status": "not_ready", "detail": "no serving bundle found"}
    return {"status": "ok", "catalog_size": int(service.index.item_ids.size)}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    service = _state.get("service")
    if service is None:
        raise HTTPException(status_code=503, detail="Service not ready: export a bundle first")
    result = service.recommend(req.session_item_ids, k=req.k)
    return RecommendResponse(
        items=[Item(**i) for i in result["items"]],
        n_context_items=result["n_context_items"],
        n_out_of_vocab=result["n_out_of_vocab"],
    )
