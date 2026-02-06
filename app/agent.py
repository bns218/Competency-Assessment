from __future__ import annotations

from app.document_processing import chunk_document, extract_metric_sentences, parse_pdf
from app.llm import ResilientLLM
from app.models import QueryTask
from app.retrieval import TfidfIndex


class DocumentAgent:
    def __init__(self, max_chunk_size: int) -> None:
        self.index = TfidfIndex()
        self.max_chunk_size = max_chunk_size
        self.llm = ResilientLLM()
        self.documents: dict[str, dict] = {}

    def ingest(self, pdf_paths: list[str]) -> tuple[int, int, list[str]]:
        all_chunks = []
        ingested_ids = []

        for path in pdf_paths:
            parsed = parse_pdf(path)
            self.documents[parsed.doc_id] = {
                "title": parsed.title,
                "abstract": parsed.abstract,
                "sections": parsed.sections,
                "tables": parsed.tables,
                "references": parsed.references,
            }
            chunks = chunk_document(parsed, max_chunk_size=self.max_chunk_size)
            all_chunks.extend(chunks)
            ingested_ids.append(parsed.doc_id)

        if all_chunks:
            self.index.add(all_chunks)

        return len(ingested_ids), self.index.chunk_count, ingested_ids

    def answer(self, question: str, task: QueryTask, top_k: int):
        hits = self.index.search(question, top_k=top_k)
        context = "\n\n".join(
            f"[doc={hit.chunk.doc_id} | section={hit.chunk.section}] {hit.chunk.text}" for hit in hits
        )

        if task == QueryTask.lookup:
            prompt = (
                "You are a factual document QA assistant. Answer using only the context. "
                "If unknown, say that explicitly.\n\n"
                f"Question: {question}\n\nContext:\n{context}"
            )
            answer = self.llm.generate(prompt)

        elif task == QueryTask.summarize:
            prompt = (
                "Summarize the key insights from the provided context in concise bullet points.\n\n"
                f"User request: {question}\n\nContext:\n{context}"
            )
            answer = self.llm.generate(prompt)

        else:
            metric_snippets = []
            for hit in hits:
                metric_snippets.extend(extract_metric_sentences(hit.chunk.text))

            prompt = (
                "Extract reported evaluation metrics (accuracy/F1/precision/recall) and return them as bullets.\n\n"
                f"Question: {question}\n\nMetric candidate sentences:\n"
                + "\n".join(metric_snippets[:20])
            )
            answer = self.llm.generate(prompt)

        return answer, hits
