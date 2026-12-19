"""Evaluate the RAG assistant on a labelled question set.

Questions come from configs/rag.yaml (evaluation.items). An empty
relevant_pmids list marks a question the corpus cannot answer.

  1. retrieval recall@k - for answerable questions, did an expected PMID come
     back in the top-k?
  2. refusals           - decline rate on unanswerable questions, and false
     decline rate on answerable ones;
  3. citation validity  - does an answer cite only sources that were given?
  4. groundedness       - LLM judge (a different local model than the
     generator, replying in JSON), to be checked against human labels.

Proportions get Wilson 95% CIs; the mean judge score a bootstrap CI. Answers
and scores are saved to a CSV: label its `human_grounded` column by hand (1/0)
and run with --kappa for judge-human agreement. Re-running the evaluation
overwrites the CSV, labels included.

Usage:
    python -m src.rag.evaluate --config configs/rag.yaml
    python -m src.rag.evaluate --config configs/rag.yaml --kappa
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from src.rag.ask import NO_EVIDENCE, answer, load_config
from src.rag.ollama_client import OllamaClient

JUDGE_SYSTEM = (
    "You are a strict evaluator. Given a question, an answer, and the numbered "
    "sources used, rate how well the answer is supported by (grounded in) the "
    "sources: 1.0 = every claim is supported, 0.0 = unsupported or hallucinated. "
    'Reply ONLY with JSON: {"score": <number between 0 and 1>}'
)


def groundedness_score(client: OllamaClient, question, answer_text, hits) -> float | None:
    if not hits:
        return None
    sources = "\n".join(f"[{i}] {doc['text']}" for i, (doc, _) in enumerate(hits, 1))
    user = f"Question: {question}\n\nAnswer: {answer_text}\n\nSources:\n{sources}"
    raw = client.chat(JUDGE_SYSTEM, user)
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    try:
        score = float(json.loads(match.group())["score"])
    except (AttributeError, ValueError, KeyError, TypeError):
        return None
    return score if 0.0 <= score <= 1.0 else None


def retrieval_hit(hits, relevant_pmids) -> int | None:
    if not relevant_pmids:
        return None  # unanswerable question: nothing relevant to retrieve
    return int(any(doc["pmid"] in set(relevant_pmids) for doc, _ in hits))


CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1], [1, 2], [1,2,3]


def cited_numbers(reply: str) -> set[int]:
    return {int(n) for group in CITATION.findall(reply) for n in group.split(",")}


def declined(reply: str) -> int:
    """1 if the assistant declined: the refusal sentence and no citations.

    Small models sometimes append the refusal sentence to a real, cited answer;
    that counts as an answer, not a decline.
    """
    has_refusal = NO_EVIDENCE.lower().rstrip(".") in reply.lower()
    has_citation = bool(cited_numbers(reply))
    return int(has_refusal and not has_citation)


def citations_valid(reply: str, n_sources: int) -> int | None:
    if n_sources == 0:
        return None  # nothing to cite: the assistant declined to answer
    cited = cited_numbers(reply)
    return int(bool(cited) and cited <= set(range(1, n_sources + 1)))


def wilson_ci(k: float, n: int, z: float = 1.96) -> list[float]:
    """Wilson 95% CI for a proportion; unlike the bootstrap, not [1, 1] at 100%."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(max(0.0, centre - half)), 3), round(float(min(1.0, centre + half)), 3)]


def mean_ci(values, n: int = 1000, seed: int = 42) -> dict | None:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None
    if set(np.unique(v)) <= {0.0, 1.0}:  # proportion: Wilson interval
        ci = wilson_ci(v.sum(), len(v))
    else:                                # continuous score: percentile bootstrap
        rng = np.random.default_rng(seed)
        boots = [rng.choice(v, len(v)).mean() for _ in range(n)]
        ci = [round(float(x), 3) for x in np.percentile(boots, [2.5, 97.5])]
    return {"mean": round(float(v.mean()), 3), "ci95": ci, "n": len(v)}


def kappa_from_csv(path: str, cut: float = 0.5) -> dict | None:
    """Judge-human agreement on the rows labelled by hand (human_grounded = 1/0)."""
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r.get("human_grounded") in {"0", "1"} and r.get("judge_score")]
    if not rows:
        return None
    human = [int(r["human_grounded"]) for r in rows]
    judge = [int(float(r["judge_score"]) >= cut) for r in rows]
    agree = float(np.mean([h == j for h, j in zip(human, judge)]))
    # Kappa is undefined when either rater used a single class.
    kappa = (round(float(cohen_kappa_score(human, judge)), 3)
             if len(set(human)) > 1 and len(set(judge)) > 1 else None)
    return {"n": len(rows), "agreement": round(agree, 3), "kappa": kappa,
            "human_ungrounded": len(human) - sum(human), "judge_ungrounded": len(judge) - sum(judge)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG assistant.")
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--kappa", action="store_true",
                        help="only compute judge-human agreement from the saved CSV")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ecfg = cfg["evaluation"]

    if args.kappa:
        print(json.dumps(kappa_from_csv(ecfg["results_csv"]), indent=2))
        return

    judge = OllamaClient(cfg["ollama"]["host"], cfg["ollama"]["embed_model"],
                         ecfg["judge_model"], cfg["ollama"]["timeout"],
                         options=cfg["ollama"].get("options"))

    rows = []
    for item in ecfg["items"]:
        reply, hits = answer(item["question"], cfg)
        answerable = bool(item.get("relevant_pmids"))
        did_decline = declined(reply)
        row = {
            "question": item["question"],
            "answerable": int(answerable),
            "answer": reply,
            "retrieved_pmids": " ".join(doc["pmid"] for doc, _ in hits),
            "retrieval_hit": retrieval_hit(hits, item.get("relevant_pmids", [])),
            "declined": did_decline,
            # Citations and groundedness only make sense for a real answer.
            "citations_valid": (citations_valid(reply, len(hits))
                                if answerable and not did_decline else None),
            "judge_score": (groundedness_score(judge, item["question"], reply, hits)
                            if answerable and not did_decline else None),
            "human_grounded": "",  # filled with 1/0 by hand, then --kappa
        }
        rows.append(row)
        print(f"[hit={row['retrieval_hit']} declined={row['declined']} "
              f"cite={row['citations_valid']} judge={row['judge_score']}] {item['question']}")

    report = {
        f"retrieval_recall_at_{cfg['retrieval']['top_k']}": mean_ci([r["retrieval_hit"] for r in rows]),
        "citation_validity": mean_ci([r["citations_valid"] for r in rows]),
        "groundedness_judge": mean_ci([r["judge_score"] for r in rows]),
        "decline_rate_unanswerable": mean_ci([r["declined"] for r in rows if not r["answerable"]]),
        "false_decline_rate_answerable": mean_ci([r["declined"] for r in rows if r["answerable"]]),
        "judge_model": ecfg["judge_model"],
        "generator_model": cfg["ollama"]["gen_model"],
    }
    Path(ecfg["results_csv"]).parent.mkdir(parents=True, exist_ok=True)
    with open(ecfg["results_csv"], "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(ecfg["report_file"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
