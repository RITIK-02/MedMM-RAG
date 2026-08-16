#!/usr/bin/env python3
"""Join IU-Xray reports to their images and write portable metadata.

Fixes carried over from prepare_iu_meta_improved.py:

  * paths are stored *relative to the repository*. The old file recorded
    absolute paths from another machine (/mnt/data/ritik/...), so every image
    was unreadable after the project moved and the image index came out empty.
  * every projection is kept. The old script mapped uid -> one filename, so
    3,615 of the 7,466 available radiographs (the second view of each study)
    were silently discarded.
  * the caption is a structured report rather than a blind concatenation of
    every column, which previously produced things like duplicated MeSH strings
    glued onto the impression.

    python scripts/prepare_iu_meta.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PATHS  # noqa: E402

KAGGLE_DIR = PATHS.raw / "iu_xray_kaggle"
IMAGES_DIR = KAGGLE_DIR / "images" / "images_normalized"


def read_csv(path: Path) -> list:
    if not path.exists():
        raise SystemExit(f"missing: {path}\nRun: python scripts/download_and_prepare.py")
    with open(path, newline="", encoding="utf-8", errors="ignore") as fh:
        return list(csv.DictReader(fh))


def clean(value) -> str:
    value = " ".join(str(value or "").split())
    return "" if value.lower() in {"none", "none.", "nan", "xxxx"} else value


def build_caption(row: dict) -> str:
    parts = []
    for label, key in (
        ("INDICATION", "indication"),
        ("COMPARISON", "comparison"),
        ("FINDINGS", "findings"),
        ("IMPRESSION", "impression"),
    ):
        value = clean(row.get(key))
        if value:
            parts.append(f"{label}: {value}")
    problems = clean(row.get("Problems"))
    if problems and problems.lower() != "normal":
        parts.append(f"PROBLEMS: {problems.replace(';', ', ')}")
    mesh = clean(row.get("MeSH"))
    if mesh:
        parts.append(f"MeSH: {mesh.replace(';', ', ')}")
    return " ".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(PATHS.image_meta))
    args = ap.parse_args(argv)

    reports = {str(r["uid"]): r for r in read_csv(KAGGLE_DIR / "indiana_reports.csv") if r.get("uid")}
    projections = defaultdict(list)
    for row in read_csv(KAGGLE_DIR / "indiana_projections.csv"):
        if row.get("uid") and row.get("filename"):
            projections[str(row["uid"])].append(row)

    written, missing_file, missing_report, empty_caption = 0, 0, 0, 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as fout:
        for uid, rows in sorted(projections.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
            report = reports.get(uid)
            if report is None:
                missing_report += len(rows)
                continue
            caption = build_caption(report)
            if not caption:
                empty_caption += 1
                caption = f"Radiology report for study {uid}; no findings or impression recorded."

            for row in rows:
                filename = row["filename"]
                image_path = IMAGES_DIR / filename
                if not image_path.exists():
                    missing_file += 1
                    continue
                projection = clean(row.get("projection"))
                fout.write(
                    json.dumps(
                        {
                            "id": Path(filename).stem.removesuffix(".dcm"),
                            # Relative to the repo root so the file survives a move.
                            "path": str(image_path.relative_to(PATHS.root)),
                            "caption": (f"{projection} view. {caption}" if projection else caption),
                            "meta": {
                                "uid": uid,
                                "filename": filename,
                                "projection": projection,
                                # Semicolon-separated, exactly as the curators
                                # wrote them - downstream ground truth splits on
                                # ";", so do not reformat these.
                                "problems": clean(report.get("Problems")),
                                "mesh": clean(report.get("MeSH")),
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1

    print(f"wrote {written} image entries to {out_path}")
    print(f"  studies: {len(projections)}   reports: {len(reports)}")
    print(f"  skipped: {missing_file} missing files, {missing_report} rows without a report")
    print(f"  {empty_caption} studies had no findings/impression text (placeholder caption used)")


if __name__ == "__main__":
    main()
