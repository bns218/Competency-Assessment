from enum import Enum
from pydantic import BaseModel, Field


class QueryTask(str, Enum):
    lookup = "lookup"
    summarize = "summarize"
    extract_results = "extract_results"


class IngestRequest(BaseModel):
    pdf_paths: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    ingested_documents: int
    chunks_indexed: int
    documents: list[str]


class QueryRequest(BaseModel):
    question: str
    task: QueryTask = QueryTask.lookup
    top_k: int = 4


class SourceChunk(BaseModel):
    doc_id: str
    section: str
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    task: QueryTask
    sources: list[SourceChunk]
    latency_ms: int


class ArxivSearchRequest(BaseModel):
    description: str
    max_results: int = 3


class ArxivPaper(BaseModel):
    title: str
    summary: str
    published: str
    pdf_url: str


class ArxivSearchResponse(BaseModel):
    results: list[ArxivPaper]
