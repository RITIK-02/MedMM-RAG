#!/usr/bin/env python3
# scripts/prepare_iu_xray_meta_improved.py
import csv, json
from pathlib import Path

ROOT = Path.cwd()
KAGGLE_DIR = ROOT / "data" / "raw" / "iu_xray_kaggle"
IMAGES_DIR = KAGGLE_DIR / "images" / "images_normalized"
REPORTS_CSV = KAGGLE_DIR / "indiana_reports.csv"
PROJ_CSV = KAGGLE_DIR / "indiana_projections.csv"
OUT_JSONL = ROOT / "data" / "raw" / "iu_xray_images_meta.jsonl"

def read_csv(p):
    if not p.exists():
        print("Missing:", p)
        return []
    with open(p, newline='', encoding='utf-8', errors='ignore') as f:
        return list(csv.DictReader(f))

def find_image_file(images_dir, filename):
    cand = images_dir / filename
    if cand.exists():
        return str(cand.resolve())
    for ext in (".jpg", ".jpeg", ".png"):
        cand2 = images_dir / (filename + ext)
        if cand2.exists():
            return str(cand2.resolve())
    from os.path import basename
    b = basename(filename)
    cand3 = images_dir / b
    if cand3.exists():
        return str(cand3.resolve())
    for ext in (".jpg", ".jpeg", ".png"):
        cand4 = images_dir / (b + ext)
        if cand4.exists():
            return str(cand4.resolve())
    return None

reports = read_csv(REPORTS_CSV)
projs = read_csv(PROJ_CSV)

proj_by_uid = {}
for r in projs:
    uid = r.get("uid") or r.get("UID") or r.get("Id")
    filename = r.get("filename") or r.get("Filename") or r.get("Image") or r.get("image")
    if uid and filename:
        proj_by_uid[str(uid)] = filename

def build_caption_from_report_row(row):
    # prefer findings + impression but fallback to many columns concatenated
    fields = []
    for key in ["findings", "Findings", "impression", "Impression", "Indication", "indication", "Problems", "problems", "comparison", "Comparison", "MeSH", "mesh", "Image", "image"]:
        v = row.get(key)
        if v and isinstance(v, str) and v.strip():
            fields.append(v.strip())
    # remove duplicates and join
    seen = set()
    out = []
    for f in fields:
        if f not in seen:
            seen.add(f)
            out.append(f)
    caption = " ".join(out).strip()
    return caption

out_count = 0
missing_images = []
with open(OUT_JSONL, "w", encoding="utf-8") as fout:
    for rep in reports:
        uid = rep.get("uid") or rep.get("UID") or rep.get("Id") or rep.get("id")
        if not uid:
            continue
        filename = proj_by_uid.get(str(uid)) or rep.get("Image") or rep.get("image") or rep.get("filename")
        if not filename:
            missing_images.append((uid, "no filename"))
            continue
        img_path = find_image_file(IMAGES_DIR, filename)
        if not img_path:
            missing_images.append((uid, filename))
            continue

        caption = build_caption_from_report_row(rep)
        # if still empty, create a synthetic caption using available short fields (uid + filename)
        if not caption:
            caption = f"Radiology report for image {filename} (uid {uid}). No findings/impression text available."

        meta = {
            "MeSH": rep.get("MeSH",""),
            "uid": uid,
            "filename": filename,
            "projections": rep.get("projections","")
        }
        obj = {"id": str(uid), "path": img_path, "caption": caption, "meta": meta}
        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out_count += 1

print(f"Wrote {out_count} IU-Xray meta entries to {OUT_JSONL}")
print("Missing image rows (examples up to 20):")
for m in missing_images[:20]:
    print(" ", m)
print("Done.")
