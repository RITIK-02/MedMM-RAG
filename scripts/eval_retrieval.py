#!/usr/bin/env python3
"""Retrieval evaluation.

Three benchmarks, all built automatically from the indexed data so there is no
hand-labelled file to maintain:

  text        PubMedQA questions -> the document holding that abstract. The
              question is stored in metadata and deliberately kept out of the
              indexed text, so this measures real retrieval rather than string
              overlap with the query.
  crossmodal  radiology report text -> the matching chest radiograph, through
              the shared BiomedCLIP space. This is the check the old code could
              not perform at all.
  image2text  radiograph -> the report of that case in the text corpus, via the
              image->report->corpus bridge.
  findings    a clinical finding ("cardiomegaly") -> radiographs whose report
              carries that label. Instance-level crossmodal retrieval on chest
              films is close to chance for any model - most studies look alike
              and most reports read "no acute cardiopulmonary abnormality" - so
              this label-level measure is the one that reflects real use.

    python scripts/eval_retrieval.py --benchmark text --n 500
    python scripts/eval_retrieval.py --benchmark text --n 500 --compare
    python scripts/eval_retrieval.py --benchmark crossmodal --n 500
    python scripts/eval_retrieval.py --benchmark findings
    python scripts/eval_retrieval.py --eval-csv eval.csv        # legacy CSV
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm.auto import tqdm  # noqa: E402

from src.config import PATHS, RETRIEVAL  # noqa: E402
from src.data.splits import load_split  # noqa: E402
from src.retrieval.retriever import MultimodalRetriever  # noqa: E402

KS = (1, 5, 10)


def dedupe(ids) -> List[str]:
    """Order-preserving unique, so one document cannot occupy several ranks."""
    return list(dict.fromkeys(ids))


def score(ranked: Sequence[str], gold: Set[str], ks=KS) -> Dict[str, float]:
    """Recall@k, MRR and nDCG for one query."""
    ranked = dedupe(ranked)
    out = {f"recall@{k}": float(any(r in gold for r in ranked[:k])) for k in ks}
    rr, dcg = 0.0, 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in gold:
            if rr == 0.0:
                rr = 1.0 / rank
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), len(ranked)) + 1))
    out["mrr"] = rr
    out["ndcg"] = dcg / ideal if ideal else 0.0
    return out


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def report(name: str, rows: List[Dict[str, float]]) -> Dict[str, float]:
    agg = aggregate(rows)
    print(f"\n=== {name} ({len(rows)} queries) ===")
    for key, value in agg.items():
        print(f"  {key:<12} {value:.4f}")
    return agg


def load_corpus_meta(path: Path, source: str, limit: int, seed: int) -> List[dict]:
    """Reservoir-sample documents of one source without loading the corpus."""
    rng = random.Random(seed)
    kept: List[dict] = []
    seen = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("source") != source:
                continue
            seen += 1
            if len(kept) < limit:
                kept.append(obj)
            else:
                j = rng.randrange(seen)
                if j < limit:
                    kept[j] = obj
    return kept


def _evaluate(queries, run: Callable[[str], List[str]], gold_of: Callable[[dict], Set[str]], desc: str):
    rows = []
    for item in tqdm(queries, desc=desc):
        ranked = run(item)
        rows.append(score(ranked, gold_of(item)))
    return rows


# ---------------------------------------------------------------- benchmarks


def bench_text(retriever: MultimodalRetriever, args) -> Dict[str, dict]:
    docs = [
        d
        for d in load_corpus_meta(Path(args.corpus), "pubmedqa", args.n * 2, args.seed)
        if (d.get("meta") or {}).get("question")
    ][: args.n]
    if not docs:
        raise SystemExit("no PubMedQA documents with a question in metadata - rebuild the corpus")

    results = {}
    configs = [("hybrid" if retriever.bm25 else "dense", None)]
    if args.compare and retriever.bm25 is not None:
        configs = [("dense", "dense"), ("bm25", "bm25"), ("hybrid", None)]
    if args.rerank:
        configs = configs + [("hybrid+rerank", "rerank")]

    saved_bm25, saved_rerank = retriever.bm25, retriever.rerank
    for label, mode in configs:
        retriever.bm25 = None if mode == "dense" else saved_bm25
        retriever.rerank = mode == "rerank"
        if mode == "bm25":
            # BM25 ranks chunks; several can belong to one document. Collapse to
            # unique doc ids the way search_text does, otherwise this arm gets
            # credited twice for the same document (which pushed nDCG above 1)
            # and is not comparable with the dense and hybrid arms.
            run = lambda d: dedupe(  # noqa: E731
                did.split("::")[0]
                for did, _ in saved_bm25.search(d["meta"]["question"], k=args.candidate_k)
            )[: max(KS)]
        else:
            run = lambda d: [  # noqa: E731
                item.doc_id
                for item in retriever.search_text(d["meta"]["question"], top_k=max(KS))
            ]
        rows = _evaluate(docs, run, lambda d: {d["id"]}, f"text/{label}")
        results[label] = report(f"text retrieval [{label}]", rows)
    retriever.bm25, retriever.rerank = saved_bm25, saved_rerank
    return results


FINDING_TEMPLATES = (
    "{label}",
    "chest radiograph showing {label}",
    "what does a chest x-ray with {label} look like?",
    "radiology report findings consistent with {label}",
)


def bench_findings_text(retriever: MultimodalRetriever, args) -> Dict[str, dict]:
    """Finding query -> every report labelled with that finding.

    The PubMedQA benchmark is saturated (recall@10 = 1.000) and unrealistic: a
    question written *from* an abstract shares its vocabulary, and exactly one
    document is correct. This one is closer to real use and much harder:

      * queries are clinical findings phrased several ways, not sentences
        lifted from the target document;
      * relevance is many-to-one - every study carrying the label counts, so
        precision@k and MAP mean something;
      * the labels live in metadata, never in the indexed text, so nothing can
        be answered by string-matching the label.

    This is the benchmark a reranker should be judged on.
    """
    labels: Dict[str, Set[str]] = {}
    with open(args.corpus, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("source") != "iu_xray_reports":
                continue
            raw = str((obj.get("meta") or {}).get("problems", ""))
            for label in raw.split(";"):
                label = label.strip().lower()
                if label and label != "normal":
                    labels.setdefault(label, set()).add(obj["id"])

    usable = {
        label: gold
        for label, gold in labels.items()
        if args.min_support <= len(gold) <= args.max_support
    }
    if not usable:
        raise SystemExit(
            "no usable finding labels - rebuild the corpus so PROBLEMS/MeSH land in metadata"
        )
    chosen = sorted(usable, key=lambda l: len(usable[l]), reverse=True)[: args.n_labels]

    saved_rerank = retriever.rerank
    variants = [("hybrid", False), ("hybrid+rerank", True)] if args.rerank else [
        ("hybrid+rerank" if saved_rerank else "hybrid", saved_rerank)
    ]

    results = {}
    for variant, use_rerank in variants:
        retriever.rerank = use_rerank
        rows, per_label = [], {}
        for label in tqdm(chosen, desc=f"findings_text/{variant}"):
            gold = usable[label]
            for template in FINDING_TEMPLATES:
                ranked = [
                    item.doc_id for item in retriever.search_text(template.format(label=label), top_k=max(KS))
                ]
                row = score(ranked, gold)
                row["precision@10"] = sum(1 for r in dedupe(ranked)[:10] if r in gold) / max(len(ranked[:10]), 1)
                rows.append(row)
            per_label[label] = {
                "support": len(gold),
                "precision@10": round(
                    sum(r["precision@10"] for r in rows[-len(FINDING_TEMPLATES):]) / len(FINDING_TEMPLATES), 3
                ),
            }

        agg = report(
            f"finding -> reports [{variant}] "
            f"({len(chosen)} labels x {len(FINDING_TEMPLATES)} phrasings, multi-relevant)", rows
        )
        print("  per-label precision@10:")
        for label, stats in sorted(per_label.items(), key=lambda kv: -kv[1]["support"])[:12]:
            print(f"    {label:<28} n={stats['support']:<5} p@10={stats['precision@10']}")
        results[f"findings_text/{variant}"] = {**agg, "per_label": per_label}

    retriever.rerank = saved_rerank
    return results


def clinical_text(report: str) -> str:
    """Keep FINDINGS/IMPRESSION; drop indication, comparison and MeSH boilerplate."""
    parts = []
    for section in ("FINDINGS", "IMPRESSION"):
        match = re.search(rf"{section}:(.*?)(?=(?:INDICATION|COMPARISON|FINDINGS|IMPRESSION|PROBLEMS|MeSH):|$)", report)
        if match and match.group(1).strip():
            parts.append(match.group(1).strip())
    text = " ".join(parts) if parts else report
    return re.sub(r"\bXXXX\b", "", text).strip()


def bench_crossmodal(retriever: MultimodalRetriever, args) -> Dict[str, dict]:
    docs = load_corpus_meta(Path(args.corpus), "iu_xray_reports", args.n, args.seed)
    if not docs:
        raise SystemExit("no IU-Xray reports in the corpus")

    def run(doc):
        query = " ".join(clinical_text(doc["text"]).split())[: args.query_chars]
        # A study has several projections; any of them counts as a hit, so match
        # on the study uid carried in the image metadata.
        return [
            str((item.metadata or {}).get("uid", item.id))
            for item in retriever.search_images_by_text(
                query, top_k=max(KS), where=None if args.image_split == "all" else {"split": args.image_split}
            )
        ]

    rows = _evaluate(docs, run, lambda d: {d["id"].replace("iu_text_", "")}, "crossmodal")
    return {"crossmodal": report("report text -> image (BiomedCLIP shared space)", rows)}


def bench_image2text(retriever: MultimodalRetriever, args) -> Dict[str, dict]:
    meta_path = Path(args.image_meta)
    if not meta_path.exists():
        raise SystemExit(f"image metadata not found: {meta_path}")
    rng = random.Random(args.seed)
    entries = [json.loads(l) for l in open(meta_path, encoding="utf-8") if l.strip()]
    for entry in entries:
        path = Path(entry["path"])
        entry["path"] = str(path if path.is_absolute() else PATHS.root / path)
    entries = [e for e in entries if Path(e["path"]).exists()]
    rng.shuffle(entries)
    entries = entries[: args.n]

    def run(entry):
        result = retriever.retrieve(image=entry["path"], top_k=max(KS))
        return [item.doc_id for item in result.text_items]

    rows = _evaluate(
        entries, run, lambda e: {f"iu_text_{(e.get('meta') or {}).get('uid', e['id'])}"}, "image2text"
    )
    return {"image2text": report("image -> report in text corpus (bridge)", rows)}


def bench_findings(retriever: MultimodalRetriever, args) -> Dict[str, dict]:
    """Zero-shot label retrieval: does a finding query pull up images with that label?"""
    meta_path = Path(args.image_meta)
    entries = [json.loads(l) for l in open(meta_path, encoding="utf-8") if l.strip()]

    label_to_ids: Dict[str, Set[str]] = {}
    for entry in entries:
        for label in str((entry.get("meta") or {}).get("problems", "")).split(";"):
            label = label.strip().lower()
            if label and label != "normal":
                label_to_ids.setdefault(label, set()).add(entry["id"])

    labels = sorted(label_to_ids, key=lambda l: len(label_to_ids[l]), reverse=True)[: args.n_labels]
    if not labels:
        raise SystemExit("no finding labels in the image metadata")

    # A fine-tuned image encoder has seen most of this collection. Restricting
    # both the gold set and the retrieval pool to held-out studies is the only
    # way the number means anything after fine-tuning.
    where = None if args.image_split == "all" else {"split": args.image_split}
    if where:
        keep = {e["id"] for e in load_split(args.image_split)}
        label_to_ids = {k: (v & keep) for k, v in label_to_ids.items()}
        label_to_ids = {k: v for k, v in label_to_ids.items() if v}
        labels = sorted(label_to_ids, key=lambda l: len(label_to_ids[l]), reverse=True)[: args.n_labels]

    rows, per_label = [], {}
    for label in labels:
        gold = label_to_ids[label]
        ranked = [
            i.id
            for i in retriever.search_images_by_text(f"chest x-ray showing {label}", top_k=max(KS), where=where)
        ]
        row = score(ranked, gold)
        row["precision@10"] = sum(1 for r in ranked[:10] if r in gold) / max(len(ranked[:10]), 1)
        rows.append(row)
        per_label[label] = {"support": len(gold), "precision@10": round(row["precision@10"], 3)}

    pool = len(entries) if args.image_split == "all" else len(load_split(args.image_split))
    agg = report(
        f"finding -> image ({len(labels)} labels, split={args.image_split}, pool={pool} images)", rows
    )
    print("  per-label precision@10 (top 10 labels by support):")
    for label, stats in sorted(per_label.items(), key=lambda kv: -kv[1]["support"])[:10]:
        print(f"    {label:<28} n={stats['support']:<5} p@10={stats['precision@10']}")
    return {"findings": {**agg, "per_label": per_label}}


def bench_csv(retriever: MultimodalRetriever, args) -> Dict[str, dict]:
    """Legacy hand-written eval.csv: query_id,query_type,query_value,ground_truth_ids."""
    rows = []
    with open(args.eval_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            gold = {x.strip() for x in row["ground_truth_ids"].split(";") if x.strip()}
            if row["query_type"].strip().lower() == "image":
                ranked = [i.id for i in retriever.search_images_by_image(row["query_value"].strip(), top_k=max(KS))]
            else:
                ranked = [i.doc_id for i in retriever.search_text(row["query_value"].strip(), top_k=max(KS))]
            rows.append(score(ranked, gold))
    return {"csv": report(f"custom eval set ({args.eval_csv})", rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark",
                    choices=["text", "findings_text", "crossmodal", "image2text", "findings", "all"],
                    default="text")
    ap.add_argument("--min-support", type=int, default=5, help="findings_text: smallest label to probe")
    ap.add_argument("--max-support", type=int, default=400, help="findings_text: largest label to probe")
    ap.add_argument("--n-labels", type=int, default=25, help="findings benchmark: how many labels to probe")
    ap.add_argument("--image-split", choices=["all", "train", "val", "test"], default="all",
                    help="restrict image benchmarks to a fine-tuning split (use 'test' after fine-tuning)")
    ap.add_argument("--eval-csv", default=None, help="evaluate a hand-written CSV instead")
    ap.add_argument("--n", type=int, default=300, help="number of queries to sample")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--compare", action="store_true", help="dense vs BM25 vs hybrid on the text benchmark")
    ap.add_argument("--rerank", action="store_true",
                    help="also evaluate with cross-encoder reranking, as an A/B against fusion alone")
    ap.add_argument("--candidate-k", type=int, default=RETRIEVAL.candidate_k,
                    help="chunks pulled per retriever before collapsing to documents")
    ap.add_argument("--corpus", default=str(PATHS.text_corpus))
    ap.add_argument("--image-meta", default=str(PATHS.image_meta))
    ap.add_argument("--query-chars", type=int, default=600)
    ap.add_argument("--out", default=str(PATHS.results / "eval_retrieval.json"))
    args = ap.parse_args()

    retriever = MultimodalRetriever(top_k=max(KS))
    print(f"text chunks: {retriever.text_collection.count()}   images: {retriever.image_collection.count()}   "
          f"bm25: {'yes' if retriever.bm25 else 'no'}")

    results: Dict[str, dict] = {}
    if args.eval_csv:
        results.update(bench_csv(retriever, args))
    else:
        benches = {
            "text": bench_text,
            "findings_text": bench_findings_text,
            "crossmodal": bench_crossmodal,
            "image2text": bench_image2text,
            "findings": bench_findings,
        }
        wanted = list(benches) if args.benchmark == "all" else [args.benchmark]
        for name in wanted:
            results.update(benches[name](retriever, args))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": args.n, "seed": args.seed, "results": results}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
