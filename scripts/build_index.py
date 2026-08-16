#!/usr/bin/env python3
"""Build the Chroma index (and the BM25 sidecar).

    python scripts/build_index.py --all                 # text + images + bm25
    python scripts/build_index.py --text --reset        # rebuild text only
    python scripts/build_index.py --images --limit 500  # quick subset
    python scripts/build_index.py --bm25                # refresh sparse index

Re-running is safe: records are upserted under stable ids, and --resume skips
ids already present so an interrupted build can be continued.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import COLLECTIONS, PATHS  # noqa: E402
from src.data.splits import split_of  # noqa: E402
from src.embeddings.index_builder import IndexBuilder  # noqa: E402


def count_lines(path: Path) -> int:
    with open(path, "rb") as fh:
        return sum(1 for line in fh if line.strip())


def read_jsonl(path: Path, limit=None):
    with open(path, "r", encoding="utf-8") as fh:
        for line in islice((l for l in fh if l.strip()), limit):
            yield json.loads(line)


def text_docs(path: Path, limit=None):
    for obj in read_jsonl(path, limit):
        text = obj.get("text") or obj.get("caption") or ""
        if not text.strip():
            continue
        yield {
            "id": obj["id"],
            "text": text,
            "meta": obj.get("meta") or {},
            "source": obj.get("source"),
            "origin_id": obj.get("origin_id"),
        }


def image_docs(path: Path, limit=None):
    missing = 0
    for obj in read_jsonl(path, limit):
        # Paths are stored relative to the repo root so the metadata stays
        # portable; older files hold absolute paths from another machine, so
        # fall back to locating the image by filename.
        img_path = Path(obj["path"])
        if not img_path.is_absolute():
            img_path = PATHS.root / img_path
        if not img_path.exists():
            candidate = PATHS.raw / "iu_xray_kaggle" / "images" / "images_normalized" / img_path.name
            if candidate.exists():
                img_path = candidate
        if not img_path.exists():
            missing += 1
            continue
        meta = dict(obj.get("meta") or {})
        meta.setdefault("uid", obj.get("id"))
        # Tag the fine-tuning split so evaluation can restrict itself to
        # held-out studies. Production retrieval ignores this field; without it
        # a fine-tuned image encoder is scored partly on its own training data.
        meta["split"] = split_of(str(meta.get("uid", obj["id"])))
        yield {
            "id": obj["id"],
            "path": str(img_path),
            "caption": obj.get("caption") or "",
            "meta": meta,
        }
    if missing:
        print(f"[index] skipped {missing} entries whose image file is missing")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", action="store_true", help="index the text corpus")
    ap.add_argument("--images", action="store_true", help="index the images")
    ap.add_argument("--bm25", action="store_true", help="(re)build the BM25 sidecar index")
    ap.add_argument("--all", action="store_true", help="all three")
    ap.add_argument("--text-jsonl", default=str(PATHS.text_corpus))
    ap.add_argument("--image-meta", default=str(PATHS.image_meta))
    ap.add_argument("--persist-dir", default=str(PATHS.chroma))
    ap.add_argument("--limit", type=int, default=None, help="only index the first N records")
    ap.add_argument("--reset", action="store_true", help="drop the collection before indexing")
    ap.add_argument("--resume", action="store_true", help="skip ids already in the collection")
    ap.add_argument("--no-chunk", action="store_true", help="index whole documents (not recommended)")
    args = ap.parse_args()

    do_text = args.text or args.all
    do_images = args.images or args.all
    do_bm25 = args.bm25 or args.all
    if not (do_text or do_images or do_bm25):
        ap.error("nothing to do: pass --text, --images, --bm25 or --all")

    builder = IndexBuilder(persist_dir=args.persist_dir)
    print(f"[index] chroma at {builder.persist_dir}")

    if do_text:
        path = Path(args.text_jsonl)
        if not path.exists():
            raise SystemExit(f"text corpus not found: {path}\nRun: python scripts/build_text_corpus.py")
        if args.reset:
            builder.reset(COLLECTIONS.text)
        skip = builder.existing_ids(COLLECTIONS.text) if args.resume else set()
        total = args.limit or count_lines(path)
        print(f"[index] {total} documents from {path} ({len(skip)} chunk ids already present)")
        builder.add_text_docs(
            text_docs(path, args.limit), chunk=not args.no_chunk, skip_ids=skip, total=total
        )

    if do_images:
        path = Path(args.image_meta)
        if not path.exists():
            raise SystemExit(f"image metadata not found: {path}\nRun: python scripts/prepare_iu_meta.py")
        if args.reset:
            builder.reset(COLLECTIONS.images)
        skip = builder.existing_ids(COLLECTIONS.images) if args.resume else set()
        total = args.limit or count_lines(path)
        print(f"[index] {total} images from {path} ({len(skip)} already present)")
        builder.add_image_docs(image_docs(path, args.limit), skip_ids=skip, total=total)

    if do_bm25:
        from src.retrieval.bm25_index import BM25Index

        index = BM25Index.build_from_chroma(builder.client, COLLECTIONS.text)
        out = index.save(PATHS.bm25)
        print(f"[bm25] saved {len(index.ids)} chunks to {out}")

    print("Index build complete.")


if __name__ == "__main__":
    main()
