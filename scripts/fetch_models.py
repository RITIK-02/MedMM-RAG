#!/usr/bin/env python3
"""Pre-download every model the pipeline needs.

Compute nodes on this cluster have no outbound network, so weights must be
fetched from a login node into the shared HF cache first; jobs then run with
HF_HUB_OFFLINE=1.

    python scripts/fetch_models.py              # encoders only
    python scripts/fetch_models.py --generator  # also the gated gemma-3 VLM
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", action="store_true", help="also fetch the generator (gated, needs `hf auth login`)")
    args = ap.parse_args()

    print(f"[fetch] text encoder: {MODELS.text_encoder}")
    from transformers import AutoModel, AutoTokenizer

    AutoTokenizer.from_pretrained(MODELS.text_encoder)
    AutoModel.from_pretrained(MODELS.text_encoder)

    print(f"[fetch] CLIP encoder: {MODELS.clip_encoder}")
    import open_clip

    open_clip.create_model_and_transforms(MODELS.clip_encoder)
    open_clip.get_tokenizer(MODELS.clip_encoder)

    if args.generator:
        print(f"[fetch] generator: {MODELS.generator}")
        from huggingface_hub import snapshot_download

        snapshot_download(MODELS.generator)

    print("[fetch] done - all weights are in the local HF cache")


if __name__ == "__main__":
    main()
