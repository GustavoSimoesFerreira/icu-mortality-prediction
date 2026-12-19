"""Fetch abstracts from PubMed via NCBI E-utilities (open, no API key needed).

Two steps: esearch returns matching PubMed IDs, efetch returns the records as
XML which we parse into simple dicts.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import requests

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def search_pubmed(query: str, retmax: int, email: str) -> list[str]:
    """Return a list of PubMed IDs matching the query."""
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retmode": "json",
        "email": email,
    }
    resp = requests.get(ESEARCH, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()["esearchresult"]["idlist"]


def fetch_abstracts(pmids: list[str], email: str, batch_size: int = 200) -> list[dict]:
    """Fetch and parse the abstract records for a list of PubMed IDs (in batches)."""
    docs: list[dict] = []
    for i in range(0, len(pmids), batch_size):
        data = {
            "db": "pubmed",
            "id": ",".join(pmids[i:i + batch_size]),
            "retmode": "xml",
            "rettype": "abstract",
            "email": email,
        }
        resp = requests.post(EFETCH, data=data, timeout=120)  # POST: long ID lists
        resp.raise_for_status()
        docs.extend(parse_pubmed_xml(resp.text))
    return docs


def parse_pubmed_xml(xml_text: str) -> list[dict]:
    """Parse PubMed XML into dicts with pmid, title, abstract, journal, year.

    Abstracts with no text are skipped. Kept pure so it can be unit-tested
    without any network access.
    """
    root = ET.fromstring(xml_text)
    docs = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID", default="") or ""
        title = art.findtext(".//ArticleTitle", default="") or ""
        parts = []
        for e in art.findall(".//Abstract/AbstractText"):
            # itertext() keeps text inside inline tags such as <i> or <sup>.
            txt = "".join(e.itertext()).strip()
            if txt:
                label = e.get("Label")
                parts.append(f"{label}: {txt}" if label else txt)
        abstract = " ".join(parts)
        journal = art.findtext(".//Journal/Title", default="") or ""
        year = (art.findtext(".//JournalIssue/PubDate/Year")
                or (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4])
        if abstract:
            docs.append(
                {
                    "pmid": pmid,
                    "title": title.strip(),
                    "abstract": abstract,
                    "journal": journal.strip(),
                    "year": year,
                }
            )
    return docs
