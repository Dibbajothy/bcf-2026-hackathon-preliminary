"""FastAPI entry point for the ConversationalDB preliminary round."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

import agent
import db
from config import settings
from models import QueryRequest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = FastAPI(
    title="ConversationalDB",
    version="1.0.0",
    # FastAPI 0.165's native OpenTelemetry middleware is incompatible with
    # opentelemetry-api 1.46 (get_logger signature), causing every request to
    # return 500. We do not use telemetry, so disable it explicitly.
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


@app.get("/health")
def health() -> JSONResponse:
    try:
        db.check_health()
    except Exception as exc:
        logging.getLogger(__name__).warning("Health check failed: %s", exc)
        return JSONResponse(
            status_code=503,
            content={"status": "error", "database": "disconnected"},
        )
    return JSONResponse(content={"status": "ok", "database": "connected"})


@app.post("/query")
def query(request: QueryRequest) -> dict:
    try:
        result = agent.answer_question(request.question, request.llm)
    except Exception as exc:
        logging.getLogger(__name__).exception("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "question": request.question,
        "llm": settings.force_gemini_model or request.llm,
        "result_type": result["result_type"],
        "columns": result["columns"],
        "rows": result["rows"],
        "meta": result["meta"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
