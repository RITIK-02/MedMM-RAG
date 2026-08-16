#!/usr/bin/env python3
"""Run one query through the pipeline.

    python scripts/run_rag_demo.py --question "key findings of cardiomegaly on CXR?"
    python scripts/run_rag_demo.py --image data/raw/.../1_IM-0001-3001.dcm.png
    python scripts/run_rag_demo.py --image xray.png --question "is there an effusion?"
    python scripts/run_rag_demo.py --question "..." --retrieval-only   # no generator needed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PATHS, RETRIEVAL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--question", default=None)
    ap.add_argument("--image", default=None, help="path to a chest radiograph")
    ap.add_argument("--top-k", type=int, default=RETRIEVAL.top_k)
    ap.add_argument("--retrieval-only", action="store_true", help="skip generation")
    ap.add_argument("--no-vlm-image", action="store_true", help="do not send the image to the generator")
    ap.add_argument("--out", default=str(PATHS.results / "rag_demo.json"))
    args = ap.parse_args()

    if not args.question and not args.image:
        ap.error("pass --question, --image, or both")
    if args.image and not Path(args.image).exists():
        ap.error(f"image not found: {args.image}")

    if args.retrieval_only:
        from src.retrieval.retriever import MultimodalRetriever

        retriever = MultimodalRetriever(top_k=args.top_k)
        result = retriever.retrieve(question=args.question, image=args.image, top_k=args.top_k)
        payload = {
            "question": args.question,
            "image": args.image,
            "text_hits": [
                {"id": i.id, "doc_id": i.doc_id, "source": i.source, "score": round(i.score, 4),
                 "retrievers": i.retrievers, "text": i.text[:400]}
                for i in result.text_items
            ],
            "image_hits": [
                {"id": i.id, "score": round(i.score, 4), "path": i.metadata.get("path"),
                 "report": i.text[:400]}
                for i in result.image_items
            ],
            "bridge_queries": result.bridge_queries,
        }
        print(json.dumps(payload, indent=2)[:4000])
    else:
        from src.inference.rag_pipeline import RAGPipeline

        pipeline = RAGPipeline(top_k=args.top_k)
        payload = pipeline.answer(
            question=args.question,
            image=args.image,
            top_k=args.top_k,
            send_image_to_vlm=not args.no_vlm_image,
        )
        print("\n=== ANSWER ===\n")
        print(payload["answer"])
        print("\n=== SOURCES ===")
        for source in payload["sources"]:
            print(f"  [{source['tag']}] {source['origin']:<18} {source['doc_id']}  (score {source['score']})")
        print("\nCitation check:", json.dumps(payload["citation_check"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
