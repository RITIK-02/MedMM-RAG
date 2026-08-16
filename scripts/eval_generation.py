#!/usr/bin/env python3
"""End-to-end generation evaluation on PubMedQA.

Reports, over a sample of questions:

  accuracy        yes/no/maybe verdict vs PubMedQA's final_decision
  token_f1        overlap with the reference long answer
  rouge_l         longest-common-subsequence F-measure against the same
  retrieval_hit   how often the source abstract was actually retrieved
  grounded        answers whose citations all resolve to a retrieved source
  cited_sources   mean number of distinct sources cited

PubMedQA's own abstract is part of the corpus, which is the intended setting
(retrieve the abstract, then answer). Pass --exclude-self to drop the gold
document from the context and measure whether the *rest* of the corpus can
carry the answer - a harder and more honest number.

Requires a running generator; see README "Serving the generator".

    python scripts/eval_generation.py --n 100
    python scripts/eval_generation.py --n 100 --exclude-self
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm.auto import tqdm  # noqa: E402

from src.config import PATHS  # noqa: E402
from src.inference.prompt_templates import RAG_PROMPT, SYSTEM_PROMPT  # noqa: E402
from src.inference.rag_pipeline import RAGPipeline  # noqa: E402
from src.serving.vllm_client import VLLMError  # noqa: E402

VERDICT_PROMPT = (
    "\nBegin your answer with exactly one of: VERDICT: YES / VERDICT: NO / VERDICT: MAYBE, "
    "then explain in two or three sentences with citations.\n"
)


def normalize(text: str) -> List[str]:
    return re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split()


def token_f1(pred: str, gold: str) -> float:
    pred_tokens, gold_tokens = normalize(pred), normalize(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred_tokens), common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l(pred: str, gold: str) -> float:
    a, b = normalize(pred), normalize(gold)
    if not a or not b:
        return 0.0
    # O(len(a) * len(b)) LCS with a rolling row.
    prev = [0] * (len(b) + 1)
    for token_a in a:
        cur = [0]
        for j, token_b in enumerate(b):
            cur.append(prev[j] + 1 if token_a == token_b else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(a), lcs / len(b)
    return 2 * precision * recall / (precision + recall)


def parse_verdict(answer: str) -> Optional[str]:
    match = re.search(r"verdict\s*[:\-]?\s*(yes|no|maybe)", answer, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    head = answer.strip()[:60].lower()
    for token in ("yes", "no", "maybe"):
        if re.match(rf"^\W*{token}\b", head):
            return token
    return None


def sample_questions(corpus: Path, n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    kept: List[dict] = []
    seen = 0
    with open(corpus, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("meta") or {}
            if obj.get("source") != "pubmedqa" or not meta.get("question") or not meta.get("final_decision"):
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
    ap.add_argument("--exclude-self", action="store_true", help="drop the gold document from the context")
    ap.add_argument("--corpus", default=str(PATHS.text_corpus))
    ap.add_argument("--out", default=str(PATHS.results / "eval_generation.json"))
    args = ap.parse_args()

    rag = RAGPipeline(top_k=args.top_k)
    if not rag.llm.is_available():
        raise SystemExit(
            f"Generator not reachable at {rag.llm.base_url}. Start it first "
            f"(sbatch slurm/serve_vllm.sbatch) and set MEDRAG_VLLM_BASE_URL."
        )

    items = sample_questions(Path(args.corpus), args.n, args.seed)
    if not items:
        raise SystemExit("no PubMedQA questions found in the corpus")
    print(f"Evaluating {len(items)} questions (exclude_self={args.exclude_self})")

    records, failures = [], 0
    for item in tqdm(items, desc="generating"):
        question = item["meta"]["question"]
        gold_answer = item["text"]
        gold_decision = str(item["meta"]["final_decision"]).lower()

        result = rag.retriever.retrieve(question=question, top_k=args.top_k + (1 if args.exclude_self else 0))
        text_items = result.text_items
        retrieval_hit = any(t.doc_id == item["id"] for t in text_items)
        if args.exclude_self:
            text_items = [t for t in text_items if t.doc_id != item["id"]][: args.top_k]

        text_block, image_block, sources = rag.build_context(text_items, result.image_items)
        prompt = RAG_PROMPT.format(
            text_context=text_block, image_context=image_block, question=question
        ) + VERDICT_PROMPT
        try:
            answer = rag.llm.chat(prompt, system=SYSTEM_PROMPT)
        except VLLMError as exc:
            failures += 1
            print(f"[warn] generation failed: {exc}")
            continue

        check = rag.verify_citations(answer, sources)
        verdict = parse_verdict(answer)
        records.append(
            {
                "id": item["id"],
                "question": question,
                "gold_decision": gold_decision,
                "verdict": verdict,
                "correct": float(verdict == gold_decision),
                "token_f1": token_f1(answer, gold_answer),
                "rouge_l": rouge_l(answer, gold_answer),
                "retrieval_hit": float(retrieval_hit),
                "grounded": float(check["grounded"]),
                "cited_sources": float(len(check["cited"])),
                "answer": answer,
            }
        )

    if not records:
        raise SystemExit("no successful generations")

    keys = ["correct", "token_f1", "rouge_l", "retrieval_hit", "grounded", "cited_sources"]
    summary: Dict[str, float] = {k: sum(r[k] for r in records) / len(records) for k in keys}
    summary["n"] = len(records)
    summary["no_verdict"] = sum(1 for r in records if r["verdict"] is None) / len(records)
    summary["generation_failures"] = failures

    # PubMedQA's labelled split is heavily "yes"-skewed, so bare accuracy is
    # easy to over-read: report the majority-class baseline next to it.
    gold_counts = Counter(r["gold_decision"] for r in records)
    pred_counts = Counter(str(r["verdict"]) for r in records)
    summary["majority_baseline"] = max(gold_counts.values()) / len(records)

    print("\n=== generation ===")
    for key, value in summary.items():
        print(f"  {key:<20} {value:.4f}" if isinstance(value, float) else f"  {key:<20} {value}")
    print(f"  {'gold labels':<20} {dict(gold_counts)}")
    print(f"  {'predicted':<20} {dict(pred_counts)}")
    if summary["correct"] < summary["majority_baseline"]:
        print(f"\n  note: accuracy ({summary['correct']:.2f}) is below the majority-class baseline "
              f"({summary['majority_baseline']:.2f}) on this skewed sample.")
    if args.exclude_self:
        print("  note: --exclude-self removes the source abstract, and the system prompt tells the "
              "model to decline when the context is insufficient, so hedged 'maybe' answers are "
              "expected here. Compare against a run without the flag.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args), "summary": summary, "records": records}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
