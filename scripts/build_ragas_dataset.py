#!/usr/bin/env python3
"""Stage 1 of the Ragas evaluation: run the pipeline and dump its traces.

Ragas cannot share an environment with chromadb (langchain vs chromadb pins),
so evaluation is split in two. This half runs in the main venv, exercises the
real pipeline, and writes a plain JSONL of traces. scripts/eval_ragas.py then
scores that file from .venv-ragas and never imports the retrieval stack.

    python scripts/build_ragas_dataset.py --n 100
    .venv-ragas/bin/python scripts/eval_ragas.py --judge-url http://<node>:<port>/v1

Requires a running generator for the answers themselves.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm.auto import tqdm  # noqa: E402

from src.config import PATHS  # noqa: E402
from src.inference.rag_pipeline import RAGPipeline  # noqa: E402
from src.serving.vllm_client import VLLMError  # noqa: E402


def sample_questions(corpus: Path, n: int, seed: int) -> list:
    rng = random.Random(seed)
    kept, seen = [], 0
    with open(corpus, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("meta") or {}
            if obj.get("source") != "pubmedqa" or not meta.get("question"):
                continue
            seen += 1
            if len(kept) < n:
                kept.append(obj)
            else:
                j = rng.randrange(seen)
                if j < n:
                    kept[j] = obj
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--exclude-self", action="store_true",
                    help="drop the source abstract from the context (harder, and the setting where "
                         "unsupported claims are most likely)")
    ap.add_argument("--corpus", default=str(PATHS.text_corpus))
    ap.add_argument("--out", default=str(PATHS.results / "ragas_input.jsonl"))
    args = ap.parse_args()

    rag = RAGPipeline(top_k=args.top_k)
    if not rag.llm.is_available():
        raise SystemExit(
            f"Generator not reachable (or serving the wrong model) at {rag.llm.base_url}. "
            f"Start it with: sbatch slurm/serve_vllm.sbatch"
        )

    items = sample_questions(Path(args.corpus), args.n, args.seed)
    if not items:
        raise SystemExit("no PubMedQA questions in the corpus")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written, failed = 0, 0

    with open(out_path, "w", encoding="utf-8") as fout:
        for item in tqdm(items, desc="generating traces"):
            question = item["meta"]["question"]
            try:
                result = rag.answer(question=question, top_k=args.top_k + (1 if args.exclude_self else 0))
            except VLLMError as exc:
                failed += 1
                print(f"[warn] {exc}")
                continue

            sources = result["sources"]
            if args.exclude_self:
                sources = [s for s in sources if s["doc_id"] != item["id"]][: args.top_k]

            fout.write(
                json.dumps(
                    {
                        "question": question,
                        "answer": result["answer"],
                        # Ragas judges claims against these passages, so they
                        # must be exactly what the generator was shown.
                        "contexts": [s["text"] for s in sources],
                        "source_tags": [s["tag"] for s in sources],
                        "source_doc_ids": [s["doc_id"] for s in sources],
                        "ground_truth": item["text"],
                        "gold_doc_id": item["id"],
                        "citation_check": result["citation_check"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    print(f"\nwrote {written} traces to {out_path} ({failed} generation failures)")
    print(f"score them with:\n  .venv-ragas/bin/python scripts/eval_ragas.py --input {out_path} "
          f"--judge-url <judge endpoint>")


if __name__ == "__main__":
    main()
