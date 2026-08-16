"""Deterministic train/val/test splits over IU-Xray.

Splitting is by **study uid**, never by image. A study contributes several
projections (frontal, lateral) that share one report, so an image-level split
would put near-identical pairs on both sides and every held-out number would be
inflated.

Both the fine-tuning script and the evaluation harness import from here, so the
test set is the same object in both places.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from src.config import PATHS

SPLITS = ("train", "val", "test")


def _bucket(uid: str, salt: str) -> float:
    """Stable hash of a uid into [0, 1) - no RNG state to get out of sync."""
    digest = hashlib.sha256(f"{salt}:{uid}".encode()).hexdigest()[:12]
    return int(digest, 16) / float(1 << 48)


def split_of(uid: str, val_fraction: float = 0.1, test_fraction: float = 0.1, salt: str = "iu-v1") -> str:
    position = _bucket(str(uid), salt)
    if position < test_fraction:
        return "test"
    if position < test_fraction + val_fraction:
        return "val"
    return "train"


def load_image_entries(meta_path: Optional[Path] = None) -> List[dict]:
    """Read the image metadata, resolving repo-relative paths."""
    meta_path = Path(meta_path or PATHS.image_meta)
    if not meta_path.exists():
        raise SystemExit(f"image metadata not found: {meta_path}\nRun: python scripts/prepare_iu_meta.py")

    entries = []
    for line in open(meta_path, encoding="utf-8"):
        if not line.strip():
            continue
        entry = json.loads(line)
        path = Path(entry["path"])
        entry["path"] = str(path if path.is_absolute() else PATHS.root / path)
        entry["uid"] = str((entry.get("meta") or {}).get("uid", entry["id"]))
        entries.append(entry)
    return entries


def partition(
    entries: Iterable[dict],
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    salt: str = "iu-v1",
) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {name: [] for name in SPLITS}
    for entry in entries:
        out[split_of(entry["uid"], val_fraction, test_fraction, salt)].append(entry)
    return out


def summarise(parts: Dict[str, List[dict]]) -> str:
    return "  ".join(
        f"{name}: {len(items)} images / {len({e['uid'] for e in items})} studies"
        for name, items in parts.items()
    )


def test_uids(**kwargs) -> set:
    """Study uids held out from fine-tuning - the only fair evaluation set."""
    return {e["uid"] for e in partition(load_image_entries(), **kwargs)["test"]}


def load_split(name: str, meta_path: Optional[Path] = None, **kwargs) -> List[dict]:
    if name == "all":
        return load_image_entries(meta_path)
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; choose from {SPLITS + ('all',)}")
    return partition(load_image_entries(meta_path), **kwargs)[name]
