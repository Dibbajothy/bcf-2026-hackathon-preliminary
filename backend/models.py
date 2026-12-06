"""Pydantic request/response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    llm: str = "gemini-2.5-flash"


class QueryResponse(BaseModel):
    question: str
    llm: str
    result_type: Literal["scalar", "record", "table"]
    columns: list[str]
    rows: list[list[Any]]
    meta: dict[str, Any]
