from __future__ import annotations

import xml.etree.ElementTree as ET

import requests

from app.models import ArxivPaper


def search_arxiv(description: str, max_results: int = 3) -> list[ArxivPaper]:
    params = {
        "search_query": f"all:{description}",
        "start": 0,
        "max_results": max_results,
    }
    response = requests.get("http://export.arxiv.org/api/query", params=params, timeout=20)
    response.raise_for_status()

    root = ET.fromstring(response.text)
    ns = {"a": "http://www.w3.org/2005/Atom"}

    papers: list[ArxivPaper] = []
    for entry in root.findall("a:entry", ns):
        title = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
        summary = (entry.findtext("a:summary", default="", namespaces=ns) or "").strip()
        published = (entry.findtext("a:published", default="", namespaces=ns) or "").strip()

        pdf_url = ""
        for link in entry.findall("a:link", ns):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "")

        papers.append(ArxivPaper(title=title, summary=summary, published=published, pdf_url=pdf_url))

    return papers
