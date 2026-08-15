import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# scripts/run_rag_demo.py
import argparse
from src.inference.rag_pipeline import RAGPipeline
import json, os

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--out", default="results/rag_demo.json")
    args = ap.parse_args()

    p = RAGPipeline()
    res = p.answer(args.question)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print("Answer:\n", res["answer"])
    print("Citation check:", res["citation_check"])
    print("Saved to", args.out)
