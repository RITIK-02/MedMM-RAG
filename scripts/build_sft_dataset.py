#!/usr/bin/env python3
"""Build a RAG-shaped SFT dataset from PubMedQA.

Each example mirrors what the model sees at inference: a question plus a
[LITERATURE AND REPORTS] block of tagged sources, with the reference long
answer (prefixed by its yes/no/maybe verdict) as the target. Training on the
same prompt shape as the pipeline is the point - a model fine-tuned on bare
Q/A pairs, as the previous stub did, learns to ignore the context block.

    python scripts/build_sft_dataset.py --n 20000
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PATHS  # noqa: E402
from src.inference.prompt_templates import RAG_PROMPT, SYSTEM_PROMPT  # noqa: E402


def contexts_of(record: dict) -> list:
    ctx = record.get("context")
    if isinstance(ctx, dict):
        return [c for c in (ctx.get("contexts") or []) if isinstance(c, str)]
    if isinstance(ctx, list):
        return [c for c in ctx if isinstance(c, str)]
    if isinstance(ctx, str):
        return [ctx]
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pubmedqa", default=str(PATHS.raw / "pubmedqa.jsonl"))
    ap.add_argument("--out", default=str(PATHS.processed / "sft_pubmedqa.jsonl"))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--val-fraction", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    source = Path(args.pubmedqa)
    if not source.exists():
        raise SystemExit(f"not found: {source}\nRun: python scripts/download_and_prepare.py")

    rng = random.Random(args.seed)
    written = val = 0
    out_path = Path(args.out)
    val_path = out_path.with_name(out_path.stem + "_val.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(source, encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as ftrain, \
         open(val_path, "w", encoding="utf-8") as fval:
        for line in fin:
            if not line.strip() or written + val >= args.n:
                continue
            record = json.loads(line)
            question = (record.get("question") or "").strip()
            answer = (record.get("long_answer") or "").strip()
            decision = (record.get("final_decision") or "").strip().upper()
            snippets = contexts_of(record)
            if not (question and answer and snippets):
                continue

            text_context = "\n\n".join(
                f"[S{i}] (pubmedqa) {' '.join(s.split())[:900]}" for i, s in enumerate(snippets[:5], start=1)
            )
            tags = " ".join(f"[S{i}]" for i in range(1, min(len(snippets), 5) + 1))
            target = f"VERDICT: {decision}\n\n{answer} {tags}" if decision else f"{answer} {tags}"

            example = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": RAG_PROMPT.format(
                            text_context=text_context,
                            image_context="No similar imaging cases retrieved.",
                            question=question,
                        ),
                    },
                    {"role": "assistant", "content": target},
                ]
            }
            if rng.random() < args.val_fraction:
                fval.write(json.dumps(example, ensure_ascii=False) + "\n")
                val += 1
            else:
                ftrain.write(json.dumps(example, ensure_ascii=False) + "\n")
                written += 1

    print(f"train: {written} -> {out_path}")
    print(f"val:   {val} -> {val_path}")


if __name__ == "__main__":
    main()
