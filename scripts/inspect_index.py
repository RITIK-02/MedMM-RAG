#!/usr/bin/env python3
"""Inspect the index and try sample queries - the quickest sanity check.

    python scripts/inspect_index.py
    python scripts/inspect_index.py --text-query "right lower lobe consolidation"
    python scripts/inspect_index.py --image data/raw/.../1_IM-0001-3001.dcm.png
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PATHS, RETRIEVAL  # noqa: E402
from src.retrieval.retriever import MultimodalRetriever  # noqa: E402


def show(title, items, k):
    print(f"\n--- {title} ---")
    if not items:
        print("  (nothing)")
    for item in items[:k]:
        tags = "+".join(item.retrievers) or item.modality
        print(f"  {item.score:6.4f} [{tags}] {item.id}")
        print(textwrap.fill(item.text[:220], width=100, initial_indent="        ", subsequent_indent="        "))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-query", default="right lower lobe consolidation")
    ap.add_argument("--image", default=None)
    ap.add_argument("--top-k", type=int, default=RETRIEVAL.top_k)
    args = ap.parse_args()

    retriever = MultimodalRetriever(top_k=args.top_k)
    print(f"chroma      {retriever.persist_dir}")
    print(f"text chunks {retriever.text_collection.count()}")
    print(f"images      {retriever.image_collection.count()}")
    print(f"bm25        {'loaded' if retriever.bm25 else 'not built'}")

    sample = retriever.text_collection.peek(limit=1)
    if sample.get("ids"):
        print(f"sample id   {sample['ids'][0]}")
        print(f"sample meta {sample['metadatas'][0]}")

    if args.text_query:
        print(f"\n==== text query: {args.text_query!r} ====")
        show("corpus (hybrid)", retriever.search_text(args.text_query, top_k=args.top_k), args.top_k)
        show("images (BiomedCLIP text->image)", retriever.search_images_by_text(args.text_query, args.top_k), args.top_k)

    if args.image:
        if not Path(args.image).exists():
            raise SystemExit(f"image not found: {args.image}")
        print(f"\n==== image query: {args.image} ====")
        result = retriever.retrieve(image=args.image, top_k=args.top_k)
        show("similar cases", result.image_items, args.top_k)
        show("corpus via bridge", result.text_items, args.top_k)


if __name__ == "__main__":
    main()
