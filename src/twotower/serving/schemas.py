"""Pydantic v2 request/response schemas for the retrieval API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    session_item_ids: list[int] = Field(
        ..., description="Raw item ids from the current session, oldest first"
    )
    k: int = Field(default=20, ge=1, le=500, description="Number of items to retrieve")


class Item(BaseModel):
    item_id: int
    score: float


class RecommendResponse(BaseModel):
    items: list[Item]
    n_context_items: int
    n_out_of_vocab: int
