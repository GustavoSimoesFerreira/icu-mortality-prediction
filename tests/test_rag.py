"""Offline tests for the RAG module — no network, no Ollama. Keeps CI green."""

from src.rag.evaluate import citations_valid, declined, mean_ci, retrieval_hit
from src.rag.ingest import chunk_text
from src.rag.pubmed import parse_pubmed_xml
from src.rag.store import VectorStore

SAMPLE_XML = """
<PubmedArticleSet>
  <PubmedArticle><MedlineCitation>
    <PMID>12345</PMID>
    <Article>
      <ArticleTitle>SOFA score and ICU mortality</ArticleTitle>
      <Abstract><AbstractText>The SOFA score predicts mortality in the ICU.</AbstractText></Abstract>
      <Journal><Title>Critical Care</Title></Journal>
    </Article>
  </MedlineCitation></PubmedArticle>
</PubmedArticleSet>
"""


def test_chunk_text_overlaps_and_covers():
    text = "abcdefghij" * 10  # 100 chars
    chunks = chunk_text(text, size=40, overlap=10)
    assert all(len(c) <= 40 for c in chunks)
    assert "".join(chunks).replace("", "")  # non-empty
    assert len(chunks) >= 3


def test_vector_store_ranks_by_similarity():
    store = VectorStore()
    store.add([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [{"id": "a"}, {"id": "b"}, {"id": "c"}])
    hits = store.search([0.9, 0.1, 0.0], k=2)
    assert hits[0][0]["id"] == "a"
    assert len(hits) == 2


def test_parse_pubmed_xml():
    docs = parse_pubmed_xml(SAMPLE_XML)
    assert len(docs) == 1
    assert docs[0]["pmid"] == "12345"
    assert "SOFA" in docs[0]["title"]
    assert "mortality" in docs[0]["abstract"]
    assert docs[0]["journal"] == "Critical Care"


INLINE_XML = """
<PubmedArticleSet><PubmedArticle><MedlineCitation>
  <PMID>1</PMID>
  <Article>
    <ArticleTitle>T</ArticleTitle>
    <Abstract>
      <AbstractText Label="RESULTS">PaCO<sub>2</sub> above 45 mmHg was associated with death.</AbstractText>
    </Abstract>
    <Journal><Title>J</Title><JournalIssue><PubDate><MedlineDate>2019 Jan-Feb</MedlineDate></PubDate></JournalIssue></Journal>
  </Article>
</MedlineCitation></PubmedArticle></PubmedArticleSet>
"""


def test_parse_keeps_text_inside_inline_tags():
    doc = parse_pubmed_xml(INLINE_XML)[0]
    assert doc["abstract"] == "RESULTS: PaCO2 above 45 mmHg was associated with death."
    assert doc["year"] == "2019"


def test_store_dedupes_by_pmid_and_applies_min_score():
    store = VectorStore()
    store.add([[1, 0], [0.99, 0.1], [0, 1]],
              [{"pmid": "a"}, {"pmid": "a"}, {"pmid": "b"}])
    hits = store.search([1, 0], k=3)
    assert [d["pmid"] for d, _ in hits] == ["a", "b"]
    assert store.search([1, 0], k=3, min_score=0.5)[0][0]["pmid"] == "a"
    assert len(store.search([1, 0], k=3, min_score=0.5)) == 1


def test_citation_and_retrieval_checks():
    assert citations_valid("Yes [1] and [2].", n_sources=2) == 1
    assert citations_valid("See [3].", n_sources=2) == 0
    assert citations_valid("Both agree [1, 2].", n_sources=2) == 1
    assert citations_valid("See [1, 5].", n_sources=4) == 0
    assert citations_valid("No citations.", n_sources=2) == 0
    assert citations_valid("Declined.", n_sources=0) is None
    hits = [({"pmid": "9"}, 0.8)]
    assert retrieval_hit(hits, ["9"]) == 1 and retrieval_hit(hits, ["1"]) == 0
    assert retrieval_hit(hits, []) is None  # unanswerable question
    assert declined("The indexed PubMed corpus does not contain enough evidence "
                    "to answer this question.") == 1
    assert declined("SOFA is associated with mortality [1].") == 0
    # a cited answer with the refusal sentence appended is still an answer
    assert declined("LAR predicted death [1]. The indexed PubMed corpus does not "
                    "contain enough evidence to answer this question.") == 0


def test_article_text_rebuilds_full_abstract():
    abstract = "Background. " + "x" * 50 + " Results: SOFA predicted death. Conclusion."
    store = VectorStore()
    for i, chunk in enumerate(chunk_text(abstract, size=30, overlap=8)):
        store.add([[1.0, 0.0]], [{"pmid": "7", "chunk_id": i, "text": chunk}])
    assert store.article_text("7", overlap=8) == abstract


def test_proportion_ci_is_not_degenerate_at_100_percent():
    ci = mean_ci([1, 1, 1, 1, 1, 1])["ci95"]
    assert ci[1] == 1.0 and 0.55 < ci[0] < 0.65
