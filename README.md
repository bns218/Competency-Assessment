# Enterprise-Ready Document Q&A AI Agent

A lightweight AI agent prototype that ingests multiple PDF documents, extracts structured content, and exposes an enterprise-oriented API for:

- Direct content lookup
- Key insight summarization
- Evaluation metric extraction (accuracy, F1, etc.)
- Bonus arXiv paper lookup via function/tool calling

## Key enterprise-focused features

- **Provider abstraction** for OpenAI/Gemini/local fallback
- **Ingestion pipeline** with structure extraction (`title`, `abstract`, `sections`, `tables`, `references`)
- **Hybrid retrieval** (TF-IDF ranking over extracted document chunks)
- **Caching** for repeated prompts
- **Observability-friendly** response metadata (latency, source sections)
- **Resilience** with configurable timeouts and retries

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

OpenAPI docs: `http://127.0.0.1:8000/docs`

## Environment variables

| Variable | Description | Default |
|---|---|---|
| `APP_ENV` | Environment name | `dev` |
| `LLM_PROVIDER` | `openai`, `gemini`, or `local` | `local` |
| `OPENAI_API_KEY` | OpenAI API key | unset |
| `OPENAI_MODEL` | OpenAI chat model | `gpt-4o-mini` |
| `GEMINI_API_KEY` | Gemini API key | unset |
| `GEMINI_MODEL` | Gemini model | `gemini-1.5-flash` |
| `LLM_TIMEOUT_SECONDS` | API timeout | `30` |
| `LLM_MAX_RETRIES` | Retry attempts | `2` |
| `CACHE_TTL_SECONDS` | Prompt cache TTL | `600` |
| `MAX_CHUNK_SIZE` | Chunk size for indexing | `1200` |

## API overview

### `POST /ingest`
Ingest one or more local PDF paths.

Request example:

```json
{
  "pdf_paths": ["./samples/paper_a.pdf", "./samples/paper_b.pdf"]
}
```

### `POST /query`
Ask the agent questions. Supported tasks:
- `lookup`
- `summarize`
- `extract_results`

Request example:

```json
{
  "question": "What are the reported accuracy and F1 values in Paper D?",
  "task": "extract_results"
}
```

### `POST /arxiv/search`
Search arXiv by free-form description.

```json
{
  "description": "graph neural network for fraud detection",
  "max_results": 3
}
```

## Notes

- If OpenAI/Gemini credentials are unavailable, the service falls back to a local deterministic summarizer/answer generator.
- This is intentionally lightweight for assessment use and can be extended with vector DBs, async worker queues, and policy guardrails.
