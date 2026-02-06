from app.document_processing import ParsedDocument, chunk_document, extract_metric_sentences


def test_chunk_document_and_metrics():
    doc = ParsedDocument(
        doc_id="paper_d.pdf",
        title="Paper D",
        abstract="A short abstract.",
        sections={"Results": "We report accuracy of 92.1% and F1-score of 0.89."},
        tables=["Model | Accuracy | F1"],
        references=["[1] Example Reference"],
    )

    chunks = chunk_document(doc, max_chunk_size=100)
    assert len(chunks) >= 4

    metric_sentences = extract_metric_sentences(doc.sections["Results"])
    assert any("accuracy" in sentence.lower() for sentence in metric_sentences)
    assert any("f1" in sentence.lower() for sentence in metric_sentences)
