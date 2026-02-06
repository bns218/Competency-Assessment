from app import arxiv_service


class DummyResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self):
        return None


def test_search_arxiv_parses_xml(monkeypatch):
    xml = """
    <feed xmlns='http://www.w3.org/2005/Atom'>
      <entry>
        <title>Sample Paper</title>
        <summary>Summary text</summary>
        <published>2024-01-01T00:00:00Z</published>
        <link title='pdf' href='http://arxiv.org/pdf/1234.5678'/>
      </entry>
    </feed>
    """

    def fake_get(*args, **kwargs):
        return DummyResponse(xml)

    monkeypatch.setattr(arxiv_service.requests, "get", fake_get)
    papers = arxiv_service.search_arxiv("sample", max_results=1)

    assert len(papers) == 1
    assert papers[0].title == "Sample Paper"
    assert papers[0].pdf_url.endswith("1234.5678")
