import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config
from monitoring.cache import get_cached, set_cached
from monitoring.logger import log_query

app = FastAPI(
    title="Call Center RAG API",
    description="Analyse intelligente de transcriptions d'appels via RAG",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Schémas de requête/réponse
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str
    agent_id: str | None = None
    call_status: str | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict[str, Any]]
    cached: bool = False


class AnalyticalAskResponse(BaseModel):
    question: str
    answer: str
    sub_queries_used: list[str]
    n_chunks_used: int
    iterations: int
    cached: bool = False


def _build_where(agent_id: str | None, call_status: str | None) -> dict[str, Any] | None:
    conditions = []
    if agent_id:
        conditions.append({"agent_id": agent_id})
    if call_status:
        conditions.append({"call_status": call_status})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


# ---------------------------------------------------------------------------
# Santé / diagnostic
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    from llm.ollama import is_available
    return {
        "status": "ok",
        "ollama_available": is_available(),
    }


# ---------------------------------------------------------------------------
# Questions simples (rag/chain.py)
# ---------------------------------------------------------------------------
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    from rag.chain import answer_question

    where = _build_where(request.agent_id, request.call_status)
    cached = get_cached(request.question, where=where, source="chain")
    if cached:
        return {**cached, "cached": True}

    start = time.perf_counter()
    try:
        result = answer_question(request.question, where=where)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    elapsed = time.perf_counter() - start

    response = {"question": result["query"], "answer": result["answer"], "sources": result["sources"]}

    log_query(
        request.question, result["answer"],
        [s["chunk_id"] for s in result["sources"]],
        elapsed, source="chain",
    )
    set_cached(request.question, response, where=where, source="chain")
    return {**response, "cached": False}


# ---------------------------------------------------------------------------
# Questions analytiques (rag/agent.py)
# ---------------------------------------------------------------------------
@app.post("/ask/analytical", response_model=AnalyticalAskResponse)
def ask_analytical(request: AskRequest):
    from rag.agent import run_agent

    where = _build_where(request.agent_id, request.call_status)
    cached = get_cached(request.question, where=where, source="agent")
    if cached:
        return {**cached, "cached": True}

    start = time.perf_counter()
    try:
        result = run_agent(request.question, where=where)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    elapsed = time.perf_counter() - start

    response = {
        "question": result["query"],
        "answer": result["answer"],
        "sub_queries_used": result["sub_queries_used"],
        "n_chunks_used": result["n_chunks_used"],
        "iterations": result["iterations"],
    }

    log_query(
        request.question, result["answer"] or "", [],
        elapsed, source="agent",
        extra={"iterations": result["iterations"], "n_chunks_used": result["n_chunks_used"]},
    )
    set_cached(request.question, response, where=where, source="agent")
    return {**response, "cached": False}


# ---------------------------------------------------------------------------
# KPI
# ---------------------------------------------------------------------------
@app.get("/kpis")
def kpis(start: str | None = None, end: str | None = None):
    from datetime import datetime
    from analysis.kpies import compute_kpis, filter_calls_by_period, load_calls

    calls = load_calls()
    if start and end:
        calls = filter_calls_by_period(calls, datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d"))
    return compute_kpis(calls)


# ---------------------------------------------------------------------------
# Rapports
# ---------------------------------------------------------------------------
@app.get("/reports/daily/{date_str}")
def daily_report(date_str: str):
    from reports.daily import generate_daily_report
    try:
        return generate_daily_report(date_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="Format de date invalide, attendu YYYY-MM-DD")


@app.get("/reports/weekly/{week_start_str}")
def weekly_report(week_start_str: str):
    from reports.weekly import generate_weekly_report
    try:
        return generate_weekly_report(week_start_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="Format de date invalide, attendu YYYY-MM-DD")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=config.API_HOST, port=config.API_PORT, reload=True)