import json
import argparse
from src.retrieval.retriever import MultimodalRetriever
from src.inference.rag_pipeline import RAGPipeline
import re
from collections import Counter

def normalize(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())

def f1(pred, gold):
    pred_t = normalize(pred).split()
    gold_t = normalize(gold).split()
    common = Counter(pred_t) & Counter(gold_t)
    same = sum(common.values())
    if same == 0:
        return 0
    p = same / len(pred_t)
    r = same / len(gold_t)
    return 2 * p * r / (p + r)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-jsonl", required=True)
    args = parser.parse_args()

    retriever = MultimodalRetriever()
    rag = RAGPipeline()

    recall_hits = 0
    total = 0
    f1_scores = []

    with open(args.eval_jsonl) as f:
        for line in f:
            obj = json.loads(line)
            q = obj["question"]
            gt_doc = obj["gt_doc_id"]
            gt_ans = obj["answer"]

            # Retrieval
            t_res, i_res = retriever.retrieve(q)
            retrieved_ids = t_res["ids"][0] + i_res["ids"][0]
            if gt_doc in retrieved_ids[:5]:
                recall_hits += 1

            # Generation
            pred = rag.answer(q)
            f1_scores.append(f1(pred, gt_ans))

            total += 1

    print("Recall@5:", recall_hits / total)
    print("F1:", sum(f1_scores) / len(f1_scores))


if __name__ == "__main__":
    main()
