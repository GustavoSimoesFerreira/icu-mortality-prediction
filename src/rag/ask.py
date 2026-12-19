"""Answer a clinical question from the PubMed corpus, with source citations.

Usage:
    python -m src.rag.ask --config configs/rag.yaml --question "What predicts ICU mortality?"

Requires a running Ollama server with the configured models pulled, and an
index already built by src.rag.ingest.
"""

from __future__ import annotations

import argparse

import yaml

from src.rag.ollama_client import OllamaClient
from src.rag.store import VectorStore

NO_EVIDENCE = "The indexed PubMed corpus does not contain enough evidence to answer this question."

SYSTEM = (
    "You are a careful clinical research assistant. You answer questions using "
    "ONLY the numbered sources provided.\n"
    "Rules:\n"
    "1. Read every source. A source is relevant if it reports any finding related "
    "to the question, even if only for one subgroup or setting (for example, one "
    "type of ICU or one country).\n"
    "2. If at least one source is relevant, answer from the relevant sources and "
    "cite them inline as [1], [2]. Add one sentence on the limits of the evidence "
    "(population, setting, design).\n"
    "3. Only if NO source reports a finding related to the question, or the sources "
    "are about a different population (for example, adults when the question is "
    "about newborns), reply with exactly this sentence and nothing else: "
    f"{NO_EVIDENCE}\n"
    "4. Never add that sentence to an answer that cites sources.\n"
    "5. Never invent facts or citations."
)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_prompt(question: str, hits: list[tuple[dict, float]]) -> str:
    lines = ["Sources:"]
    for i, (doc, _) in enumerate(hits, 1):
        lines.append(
            f"[{i}] {doc['title']} ({doc['journal']}, {doc['year']}; PMID {doc['pmid']})\n"
            f"{doc['text']}\n"
        )
    lines.append(f"\nQuestion: {question}")
    return "\n".join(lines)


def answer(question: str, cfg: dict) -> tuple[str, list[tuple[dict, float]]]:
    store = VectorStore.load(cfg["paths"]["index_file"], cfg["paths"]["docs_file"])
    client = OllamaClient(
        cfg["ollama"]["host"],
        cfg["ollama"]["embed_model"],
        cfg["ollama"]["gen_model"],
        cfg["ollama"]["timeout"],
        options=cfg["ollama"].get("options"),
    )
    query_vector = client.embed(f"search_query: {question}")
    hits = store.search(
        query_vector,
        k=cfg["retrieval"]["top_k"],
        min_score=cfg["retrieval"].get("min_score"),
    )
    if not hits:
        return NO_EVIDENCE, hits
    # Give the LLM the whole abstract, not only the best-matching chunk:
    # results and conclusions often sit in a different chunk.
    overlap = cfg["chunking"]["overlap"]
    hits = [({**doc, "text": store.article_text(doc["pmid"], overlap)}, score)
            for doc, score in hits]
    reply = client.chat(SYSTEM, build_prompt(question, hits))
    return reply, hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the RAG assistant a question.")
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    reply, hits = answer(args.question, cfg)
    print("\n=== ANSWER ===\n")
    print(reply)
    print("\n=== SOURCES USED ===")
    for i, (doc, score) in enumerate(hits, 1):
        print(f"[{i}] {doc['title']} (PMID {doc['pmid']}) — similarity {score:.3f}")


if __name__ == "__main__":
    main()
