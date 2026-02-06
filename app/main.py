from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException

from app.agent import DocumentAgent
from app.arxiv_service import search_arxiv
from app.config import settings
from app.models import (
    ArxivSearchRequest,
    ArxivSearchResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceChunk,
)

app = FastAPI(title="Enterprise Document Q&A Agent", version="0.1.0")
agent = DocumentAgent(max_chunk_size=settings.max_chunk_size)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "env": settings.app_env, "provider": settings.llm_provider}


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(payload: IngestRequest) -> IngestResponse:
    if not payload.pdf_paths:
        raise HTTPException(status_code=400, detail="pdf_paths cannot be empty")

    try:
        ingested_count, total_chunks, doc_ids = agent.ingest(payload.pdf_paths)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(ingested_documents=ingested_count, chunks_indexed=total_chunks, documents=doc_ids)


@app.post("/query", response_model=QueryResponse)
def query_documents(payload: QueryRequest) -> QueryResponse:
    start = time.perf_counter()
    answer, hits = agent.answer(payload.question, payload.task, payload.top_k)
    latency_ms = int((time.perf_counter() - start) * 1000)

    sources = [
        SourceChunk(
            doc_id=hit.chunk.doc_id,
            section=hit.chunk.section,
            text=hit.chunk.text,
            score=round(hit.score, 5),
        )
        for hit in hits
    ]

    return QueryResponse(answer=answer, task=payload.task, sources=sources, latency_ms=latency_ms)


@app.post("/arxiv/search", response_model=ArxivSearchResponse)
def arxiv_lookup(payload: ArxivSearchRequest) -> ArxivSearchResponse:
    papers = search_arxiv(payload.description, max_results=payload.max_results)
    return ArxivSearchResponse(results=papers)
