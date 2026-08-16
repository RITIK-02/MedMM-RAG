#!/usr/bin/env python3
"""Stage 2 of the Ragas evaluation: score pipeline traces with an LLM judge.

Run this with the isolated interpreter, never the main one:

    .venv-ragas/bin/python scripts/eval_ragas.py \
        --input results/ragas_input.jsonl \
        --judge-url http://<node>:<port>/v1 \
        --judge-model openai/gpt-oss-120b

Why this exists: our own `citation_check` only verifies that a [S3] tag
resolves to a retrieved source. It is syntactic. It cannot tell whether S3
actually supports the sentence it is attached to, which is the failure mode
that matters for a medical assistant. Ragas' faithfulness decomposes an answer
into claims and asks the judge whether each is entailed by the retrieved
context - that is the number our harness was missing.

Metrics:
  faithfulness       fraction of claims entailed by the retrieved contexts
  context_precision  are the retrieved passages actually relevant, and ranked well
  context_recall     does the retrieved context cover the reference answer
  answer_relevancy   (needs --embeddings-url) does the answer address the question

The judge must not be the model being graded; see README.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def load_traces(path: Path) -> list:
    if not path.exists():
        raise SystemExit(f"not found: {path}\nRun scripts/build_ragas_dataset.py first (main venv).")
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if not rows:
        raise SystemExit(f"{path} is empty")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="results/ragas_input.jsonl")
    ap.add_argument("--out", default="results/eval_ragas.json")
    ap.add_argument("--judge-url", required=True, help="OpenAI-compatible endpoint of the judge model")
    ap.add_argument("--judge-model", default="openai/gpt-oss-120b")
    ap.add_argument("--embeddings-url", default=None, help="enables answer_relevancy")
    ap.add_argument("--embeddings-model", default=None)
    ap.add_argument("--timeout", type=int, default=600,
                    help="per-job timeout; ragas defaults to 180s, which a reasoning judge "
                         "under concurrent load blows through")
    ap.add_argument("--max-workers", type=int, default=4,
                    help="concurrent judge calls; ragas defaults to 16, which queues one vLLM "
                         "instance deep enough that every job times out")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="faithfulness emits a JSON claim list per answer; too low a cap truncates "
                         "it, the parse fails, and the metric silently comes back as nan")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N traces")
    args = ap.parse_args()

    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import EvaluationDataset, evaluate
        from ragas.dataset_schema import SingleTurnSample
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import context_precision, context_recall, faithfulness
        from ragas.run_config import RunConfig
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"{exc}\n\nRun this with the isolated interpreter:\n"
            f"  .venv-ragas/bin/python scripts/eval_ragas.py ...\n"
            f"Create it with:\n"
            f"  uv venv .venv-ragas --python 3.12\n"
            f"  uv pip install --python .venv-ragas/bin/python -r requirements-ragas.txt"
        ) from exc

    traces = load_traces(Path(args.input))
    if args.limit:
        traces = traces[: args.limit]

    # vLLM ignores the key but the client insists on one being present.
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    # Ragas posts usage events to an external endpoint by default. Opt out:
    # this pipeline handles clinical text and nothing should leave the cluster.
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

    run_config = RunConfig(timeout=args.timeout, max_workers=args.max_workers, max_retries=3)
    judge = LangchainLLMWrapper(
        ChatOpenAI(
            model=args.judge_model,
            base_url=args.judge_url,
            api_key="EMPTY",
            temperature=0.0,
            timeout=args.timeout,
            max_retries=2,
            max_tokens=args.max_tokens,
        ),
        run_config=run_config,
    )

    metrics = [faithfulness, context_precision, context_recall]
    embeddings = None
    if args.embeddings_url:
        from ragas.metrics import answer_relevancy

        embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(
                model=args.embeddings_model or "text-embedding",
                base_url=args.embeddings_url,
                api_key="EMPTY",
            )
        )
        metrics.append(answer_relevancy)

    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=t["question"],
                response=t["answer"],
                retrieved_contexts=t["contexts"],
                reference=t["ground_truth"],
            )
            for t in traces
        ]
    )

    print(f"scoring {len(dataset)} traces with judge={args.judge_model} at {args.judge_url}")
    print(f"metrics: {[m.name for m in metrics]}\n")

    result = evaluate(
        dataset=dataset, metrics=metrics, llm=judge, embeddings=embeddings, run_config=run_config
    )

    print("\n=== ragas ===")
    scores = {}
    for name, value in result._repr_dict.items() if hasattr(result, "_repr_dict") else dict(result).items():
        scores[name] = float(value)
        print(f"  {name:<20} {float(value):.4f}")

    # Our syntactic citation check, side by side with the semantic one.
    grounded = [t.get("citation_check", {}).get("grounded") for t in traces]
    grounded = [g for g in grounded if g is not None]
    if grounded:
        syntactic = sum(bool(g) for g in grounded) / len(grounded)
        print(f"\n  {'citation_resolves':<20} {syntactic:.4f}   (our syntactic check, for comparison)")
        scores["citation_resolves"] = syntactic
        if "faithfulness" in scores and scores["faithfulness"] < syntactic - 0.05:
            print("\n  note: faithfulness is materially below the citation check - answers cite real "
                  "sources that do not actually support the claims. That gap is exactly what the "
                  "syntactic check cannot see.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args), "n": len(traces), "scores": scores}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
