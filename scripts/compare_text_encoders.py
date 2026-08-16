#!/usr/bin/env python3
"""Compare candidate dense text encoders for the corpus retriever.

Why this exists: the original encoder (PubMedBERT, mean-pooled) scored
recall@10 = 0.13 on the text benchmark against BM25's 0.98. PubMedBERT was
never contrastively trained, so its mean-pooled vectors are not a retrieval
space. This script picks a replacement on evidence.

Method: sample N PubMedQA documents, embed documents and their questions with
each candidate, and rank by exact cosine similarity (no ANN index, no BM25) so
the comparison isolates the encoder. Retrieval is against the sample only, so
the absolute numbers are optimistic relative to the full 289k-chunk index --
the ranking between encoders is the point.

    python scripts/compare_text_encoders.py --n 5000
    sbatch slurm/compare_encoders.sbatch --n 5000
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.config import PATHS  # noqa: E402

# label, hf id, pooling, query prefix, document prefix
CANDIDATES = [
    ("PubMedBERT (current)", "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", "mean", "", ""),
    ("NeuML pubmedbert-embeddings", "NeuML/pubmedbert-base-embeddings", "mean", "", ""),
    ("MedEmbed-base-v0.1", "abhinand/MedEmbed-base-v0.1", "mean", "", ""),
    ("BGE-base-en-v1.5", "BAAI/bge-base-en-v1.5", "cls",
     "Represent this sentence for searching relevant passages: ", ""),
]


def sample_docs(corpus: Path, n: int, seed: int) -> list:
    """Reservoir-sample PubMedQA documents that carry a question in metadata."""
    rng = random.Random(seed)
    kept, seen = [], 0
    with open(corpus, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("source") != "pubmedqa" or not (obj.get("meta") or {}).get("question"):
                continue
            seen += 1
            if len(kept) < n:
                kept.append(obj)
            else:
                j = rng.randrange(seen)
                if j < n:
                    kept[j] = obj
    return kept


def evaluate(embedder, texts, queries, pooling, q_prefix, d_prefix, batch_size):
    docs = embedder.embed([d_prefix + t for t in texts], batch_size=batch_size, pooling=pooling)
    qs = embedder.embed([q_prefix + q for q in queries], batch_size=batch_size, pooling=pooling)

    gold = np.arange(len(texts))
    ranks = np.empty(len(texts), dtype=np.int64)
    # Chunked matmul: the full N x N similarity matrix is large for N >= 20k.
    step = 512
    for start in range(0, len(qs), step):
        sims = qs[start : start + step] @ docs.T
        block_gold = gold[start : start + step]
        gold_scores = sims[np.arange(len(block_gold)), block_gold][:, None]
        # rank = 1 + how many documents score strictly higher than the gold one
        ranks[start : start + step] = 1 + (sims > gold_scores).sum(axis=1)

    return {
        "recall@1": float((ranks <= 1).mean()),
        "recall@5": float((ranks <= 5).mean()),
        "recall@10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "median_rank": float(np.median(ranks)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5000, help="documents (and queries) to sample")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--corpus", default=str(PATHS.text_corpus))
    ap.add_argument("--out", default=str(PATHS.results / "encoder_comparison.json"))
    args = ap.parse_args()

    docs = sample_docs(Path(args.corpus), args.n, args.seed)
    if not docs:
        raise SystemExit("no PubMedQA documents with questions found - rebuild the corpus")
    texts = [d["text"] for d in docs]
    queries = [d["meta"]["question"] for d in docs]
    print(f"{len(docs)} documents, {len(queries)} queries (retrieval pool = the sample)\n")
    print(f"{'encoder':<32}{'R@1':>8}{'R@5':>8}{'R@10':>8}{'MRR':>8}{'median':>9}{'secs':>8}")
    print("-" * 79)

    from src.embeddings.text_embedder import TextEmbedder

    results = {}
    for label, name, pooling, q_prefix, d_prefix in CANDIDATES:
        started = time.time()
        try:
            embedder = TextEmbedder(model_name=name)
            scores = evaluate(embedder, texts, queries, pooling, q_prefix, d_prefix, args.batch_size)
        except Exception as exc:
            print(f"{label:<32} SKIPPED ({type(exc).__name__}: {str(exc)[:60]})")
            continue
        elapsed = time.time() - started
        scores["model"] = name
        scores["pooling"] = pooling
        results[label] = scores
        print(f"{label:<32}{scores['recall@1']:>8.3f}{scores['recall@5']:>8.3f}"
              f"{scores['recall@10']:>8.3f}{scores['mrr']:>8.3f}{scores['median_rank']:>9.0f}{elapsed:>8.0f}")
        del embedder

    if results:
        best = max(results, key=lambda k: results[k]["recall@10"])
        print(f"\nbest by recall@10: {best}  ({results[best]['model']})")
        print(f"set it with: MEDRAG_TEXT_ENCODER={results[best]['model']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": len(docs), "seed": args.seed, "results": results}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
