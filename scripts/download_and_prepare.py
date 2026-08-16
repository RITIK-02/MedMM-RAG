"""
Downloads (when possible) and prepares datasets:
  - IU-Xray style dataset from Kaggle (raddar/chest-xrays-indiana-university)
  - PubMedQA from HuggingFace (qiaojin/PubMedQA)
  - PubMed abstracts from Kaggle (bonhart/pubmed-abstracts)
  - MedMCQA from HuggingFace (openlifescienceai/medmcqa)

Outputs (JSONL) saved under: data/raw/
  - iu_xray_images_meta.jsonl
  - pubmed_abstracts.jsonl
  - pubmedqa.jsonl
  - medmcqa_qa.jsonl
"""
import os
import sys
import json
import csv
import subprocess
from pathlib import Path
from datasets import load_dataset
import shutil
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import PATHS  # noqa: E402

# Anchored to the repository so the script behaves the same from any cwd.
ROOT = PATHS.root
RAW = PATHS.raw
RAW.mkdir(parents=True, exist_ok=True)

# ---------------------------
# Helper utilities
# ---------------------------
def run(cmd):
    print(">", " ".join(str(x) for x in cmd))
    subprocess.check_call([str(x) for x in cmd])

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ---------------------------
# Kaggle download helper with kagglehub fallback
# ---------------------------
def kaggle_download(dataset_slug: str, out_dir: Path):
    """
    Downloads Kaggle dataset if kaggle CLI is available and credentials present.
    Falls back to kagglehub (no credentials required) if installed.
    Returns True on success, False otherwise.
    """
    ensure_dir(out_dir)

    # 1) Try kaggle CLI if credentials present
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_kaggle_cli = shutil.which("kaggle") is not None
    has_kaggle_creds = kaggle_json.exists() or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))

    if has_kaggle_cli and has_kaggle_creds:
        try:
            run(["kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(out_dir), "--unzip", "--force"])
            print(f"[KAGGLE] Download/unzip complete for {dataset_slug} into {out_dir}")
            return True
        except Exception as e:
            print("[KAGGLE ERROR]", e)
            # continue to try kagglehub fallback

    # 2) Fallback: try kagglehub (no credentials)
    try:
        import kagglehub
        print("[KAGGLEHUB] Trying kagglehub.dataset_download for", dataset_slug)
        path = kagglehub.dataset_download(dataset_slug)  # returns path to cached dataset
        if path:
            # copy cached dataset into out_dir (preserve structure)
            src = Path(path)
            # if src is a file (zip), try to extract; else copy dir contents
            if src.is_file() and src.suffix in (".zip",):
                import zipfile
                try:
                    with zipfile.ZipFile(src, "r") as z:
                        z.extractall(out_dir)
                except Exception as e:
                    print("[KAGGLEHUB] zip extraction failed:", e)
                    return False
            else:
                # copy tree contents (merge)
                for child in src.iterdir():
                    target = out_dir / child.name
                    if target.exists():
                        if target.is_dir():
                            # merge directories
                            for sub in child.iterdir():
                                dest = target / sub.name
                                if sub.is_dir():
                                    shutil.copytree(sub, dest, dirs_exist_ok=True)
                                else:
                                    shutil.copy2(sub, dest)
                        else:
                            # overwrite file
                            shutil.copy2(child, target)
                    else:
                        if child.is_dir():
                            shutil.copytree(child, out_dir / child.name)
                        else:
                            shutil.copy2(child, out_dir / child.name)
            print(f"[KAGGLEHUB] Copied dataset to {out_dir}")
            return True
    except Exception as e:
        print("[KAGGLEHUB] Not available or failed:", str(e))

    # 3) If neither worked:
    print(f"[KAGGLE SKIP] Could not fetch {dataset_slug}. Please either:")
    print("  - ensure kaggle CLI + ~/.kaggle/kaggle.json exists OR")
    print("  - install/configure kagglehub, or")
    print(f"  - manually download and place extracted files under: {out_dir}")
    return False

# ---------------------------
# Utility to find 'images_normalized' dir and CSVs robustly
# ---------------------------
def find_images_dir_and_csvs(base_dir: Path):
    # Look for images/images_normalized anywhere under base_dir
    images_dir = None
    for p in base_dir.rglob("images_normalized"):
        if p.is_dir():
            images_dir = p
            break

    # find csvs in the top-level of base_dir or immediate subfolders
    csvs = list(base_dir.glob("*.csv"))
    if not csvs:
        # search deeper but avoid scanning entire filesystem
        csvs = list(base_dir.rglob("*.csv"))
    return images_dir, csvs

# # ---------------------------
# # 1) Prepare IU-Xray (Indiana) from Kaggle
# # ---------------------------
# def prepare_iu_xray(kaggle_slug="raddar/chest-xrays-indiana-university"):
#     out_base = RAW / "iu_xray_kaggle"
#     ok = kaggle_download(kaggle_slug, out_base)
#     if not ok:
#         print("[IU-XRAY] Skipping automatic IU-Xray prep. Place the folder structure like:")
#         print("  data/raw/iu_xray_kaggle/images/images_normalized/*.jpg and the CSV files in the parent dir")
#         return

#     images_dir, csvs = find_images_dir_and_csvs(out_base)
#     if not images_dir:
#         print("[IU-XRAY] images directory not found under", out_base)
#         # also look for images directory variants
#         alt = list(out_base.rglob("images"))
#         if alt:
#             print("[IU-XRAY] found possible images dirs (examples):", alt[:3])
#         return

#     reports_csv = None
#     projections_csv = None
#     for p in csvs:
#         name = p.name.lower()
#         if "report" in name or "reports" in name or "indiana" in name:
#             reports_csv = p
#         if "projection" in name or "projections" in name:
#             projections_csv = p

#     if not reports_csv:
#         # try heuristics: pick the largest CSV file (likely the reports)
#         if csvs:
#             reports_csv = max(csvs, key=lambda p: p.stat().st_size)
#             print("[IU-XRAY] No explicit reports CSV found; using largest CSV:", reports_csv)

#     if not reports_csv or not reports_csv.exists():
#         print("[IU-XRAY] indiana_reports.csv not found automatically; look in", out_base)
#         return

#     out_jsonl = RAW / "iu_xray_images_meta.jsonl"
#     print("[IU-XRAY] Writing image meta JSONL to", out_jsonl)
#     with open(reports_csv, newline='', encoding='utf-8', errors='ignore') as f_in, open(out_jsonl, "w", encoding="utf-8") as fout:
#         reader = csv.DictReader(f_in)
#         for i, row in enumerate(reader):
#             # columns: uid,MeSH,Problems,Image,Indication,comparison,findings,impression
#             uid = row.get("uid", f"iu_{i}") or f"iu_{i}"
#             filename = row.get("Image") or row.get("image") or row.get("filename") or row.get("file") or row.get("FileName")
#             if not filename:
#                 # try to infer from other columns
#                 # sometimes the CSV contains a relative path in another column
#                 candidate_keys = [k for k in row.keys() if "file" in k.lower() or "image" in k.lower()]
#                 for k in candidate_keys:
#                     v = row.get(k)
#                     if v and len(str(v).strip()) > 0:
#                         filename = v
#                         break
#             if not filename:
#                 # skip row if cannot find filename
#                 print(f"[IU-XRAY] warning: skipping row {i} missing filename")
#                 continue

#             fn = str(filename).strip()
#             # some CSVs have paths, reduce to basename
#             bn = Path(fn).name

#             # file path resolution: try multiple possible locations
#             candidate = images_dir / bn
#             if not candidate.exists():
#                 # sometimes filename already has extension or doesn't
#                 if not bn.lower().endswith((".jpg", ".jpeg", ".png")):
#                     candidate = images_dir / (bn + ".jpg")
#                     if not candidate.exists():
#                         candidate = images_dir / (bn + ".png")
#             if not candidate.exists():
#                 # As a last resort, try to find any file in images_dir that contains the basename (case-insensitive)
#                 for p in images_dir.iterdir():
#                     if bn.lower().split(".")[0] in p.name.lower():
#                         candidate = p
#                         break

#             if not candidate.exists():
#                 print("[IU-XRAY] warning: image not found for", bn)
#                 continue

#             findings = row.get("findings", "") or row.get("Finding", "") or ""
#             impression = row.get("impression", "") or row.get("Impression", "") or ""
#             caption = (findings.strip() + " " + impression.strip()).strip()
#             if not caption:
#                 caption = row.get("Indication", "") or row.get("Problems", "") or "No caption available"

#             obj = {
#                 "id": str(uid),
#                 "path": str(candidate.resolve()),
#                 "caption": caption,
#                 "meta": {
#                     "MeSH": row.get("MeSH", ""),
#                     "uid": uid,
#                     "filename": bn,
#                     "projections": row.get("projections", "") or row.get("Projection", "")
#                 }
#             }
#             fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
#     print("[IU-XRAY] Completed IU-Xray JSONL")

# ---------------------------
# Robust filename resolver for IU-Xray images
# ---------------------------
import re

def resolve_image_path(images_dir: Path, filename_str: str, max_rglob_matches=5):
    """
    Try many heuristics to resolve a filename string from CSV to an actual file path in images_dir.
    Returns Path if found, else None.
    """
    if not filename_str:
        return None

    # normalize input
    s = str(filename_str).strip()
    if not s:
        return None

    # If the cell contains a path, take basename
    bn = Path(s).name

    # Candidate variants to test (in priority order)
    exts = [".dcm.png", ".png", ".jpg", ".jpeg"]
    cand_names = []

    # 1) raw basename as-is
    cand_names.append(bn)

    # 2) try common extensions if missing
    if not any(bn.lower().endswith(ext) for ext in exts):
        for e in exts:
            cand_names.append(bn + e)

    # 3) replace spaces with underscores / hyphens
    if " " in bn:
        cand_names.append(bn.replace(" ", "_"))
        cand_names.append(bn.replace(" ", "-"))
        for e in exts:
            cand_names.append(bn.replace(" ", "_") + e)
            cand_names.append(bn.replace(" ", "-") + e)

    # 4) remove problematic characters (keep . and _)
    cleaned = re.sub(r"[^\w\.-]", "", bn)
    if cleaned and cleaned != bn:
        cand_names.append(cleaned)
        for e in exts:
            cand_names.append(cleaned + e)

    # 5) if bn looks like 'Chest XXXX and lateral' it's probably not a filename.
    #    pick a token from it (longest token > 3 chars) and try substring search.
    tokens = [t for t in re.split(r"[ _\-\/]+", re.sub(r"[^\w\s\-\/]", " ", s)) if len(t) > 3]
    token = tokens[0] if tokens else None

    # Now test explicit candidates under images_dir
    for name in cand_names:
        candidate = images_dir / name
        if candidate.exists():
            return candidate
        # also try case-insensitive match by scanning direct children (cheap)
        for p in images_dir.iterdir():
            if p.name.lower() == name.lower():
                return p

    # If still not found, try a limited rglob substring search using token(s).
    # This is slower; restrict to files and limited matches.
    if token:
        token_low = token.lower()
        matches = []
        for p in images_dir.rglob("*"):
            if p.is_file():
                n = p.name.lower()
                if token_low in n:
                    matches.append(p)
                    if len(matches) >= max_rglob_matches:
                        break
        if matches:
            # Heuristic: prefer files ending with .dcm.png, else choose first
            for m in matches:
                if m.name.lower().endswith(".dcm.png"):
                    return m
            return matches[0]

    # final fallback: if images_dir contains exactly one image file, return it (useful for toy datasets)
    pics = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".dcm.png")]
    if len(pics) == 1:
        return pics[0]

    return None


# ---------------------------
# 1) Prepare IU-Xray (Indiana) from Kaggle — revised to use projections CSV for filename
# ---------------------------
def prepare_iu_xray(kaggle_slug="raddar/chest-xrays-indiana-university"):
    out_base = RAW / "iu_xray_kaggle"
    ok = kaggle_download(kaggle_slug, out_base)
    if not ok:
        print("[IU-XRAY] Skipping automatic IU-Xray prep. Place the folder structure like:")
        print("  data/raw/iu_xray_kaggle/images/images_normalized/*.jpg and the CSV files in the parent dir")
        return

    images_dir, csvs = find_images_dir_and_csvs(out_base)
    if not images_dir:
        print("[IU-XRAY] images directory not found under", out_base)
        alt = list(out_base.rglob("images"))
        if alt:
            print("[IU-XRAY] found possible images dirs (examples):", alt[:3])
        return

    # Identify reports CSV (for text fields) and projections CSV (for filename mapping)
    reports_csv = None
    projections_csv = None
    for p in csvs:
        name = p.name.lower()
        if "report" in name or "reports" in name or "indiana" in name:
            # prefer reports-looking files
            if reports_csv is None:
                reports_csv = p
        if "projection" in name or "projections" in name:
            projections_csv = p

    # heuristics if not found explicitly
    if not reports_csv and csvs:
        # use largest CSV as reports (likely)
        reports_csv = max(csvs, key=lambda p: p.stat().st_size)
        print("[IU-XRAY] No explicit reports CSV found; using largest CSV:", reports_csv)

    if not projections_csv:
        # try to find a second CSV that isn't the reports CSV and has 'file' or 'name' columns by peeking
        for p in csvs:
            if p == reports_csv:
                continue
            try:
                with open(p, newline='', encoding='utf-8', errors='ignore') as f:
                    rdr = csv.reader(f)
                    headers = next(rdr, [])
                    headers_l = [h.lower() for h in headers]
                    if any("file" in h or "filename" in h or "image" in h for h in headers_l):
                        projections_csv = p
                        print("[IU-XRAY] heuristically selected projections CSV:", projections_csv)
                        break
            except Exception:
                continue

    if not reports_csv or not reports_csv.exists():
        print("[IU-XRAY] reports CSV not found automatically; look in", out_base)
        return

    # Metadata is written by scripts/prepare_iu_meta.py, which keeps every
    # projection (not one per study), stores repo-relative paths so the file
    # survives a move, and builds a structured caption. Duplicating that logic
    # here is how the two versions drifted apart in the first place.
    print("[IU-XRAY] Building image metadata via scripts/prepare_iu_meta.py")
    import prepare_iu_meta

    prepare_iu_meta.main([])
    print("[IU-XRAY] Completed IU-Xray JSONL")

# ---------------------------
# Robust filename resolver for IU-Xray images
# ---------------------------
import re

def resolve_image_path(images_dir: Path, filename_str: str, max_rglob_matches=5):
    """
    Try many heuristics to resolve a filename string from CSV to an actual file path in images_dir.
    Returns Path if found, else None.
    """
    if not filename_str:
        return None

    # normalize input
    s = str(filename_str).strip()
    if not s:
        return None

    # If the cell contains a path, take basename
    bn = Path(s).name

    # Candidate variants to test (in priority order)
    exts = [".dcm.png", ".png", ".jpg", ".jpeg"]
    cand_names = []

    # 1) raw basename as-is
    cand_names.append(bn)

    # 2) try common extensions if missing
    if not any(bn.lower().endswith(ext) for ext in exts):
        for e in exts:
            cand_names.append(bn + e)

    # 3) replace spaces with underscores / hyphens
    if " " in bn:
        cand_names.append(bn.replace(" ", "_"))
        cand_names.append(bn.replace(" ", "-"))
        for e in exts:
            cand_names.append(bn.replace(" ", "_") + e)
            cand_names.append(bn.replace(" ", "-") + e)

    # 4) remove problematic characters (keep . and _)
    cleaned = re.sub(r"[^\w\.-]", "", bn)
    if cleaned and cleaned != bn:
        cand_names.append(cleaned)
        for e in exts:
            cand_names.append(cleaned + e)

    # 5) if bn looks like 'Chest XXXX and lateral' it's probably not a filename.
    #    pick a token from it (longest token > 3 chars) and try substring search.
    tokens = [t for t in re.split(r"[ _\-\/]+", re.sub(r"[^\w\s\-\/]", " ", s)) if len(t) > 3]
    token = tokens[0] if tokens else None

    # Now test explicit candidates under images_dir
    for name in cand_names:
        candidate = images_dir / name
        if candidate.exists():
            return candidate
        # also try case-insensitive match by scanning direct children (cheap)
        for p in images_dir.iterdir():
            if p.name.lower() == name.lower():
                return p

    # If still not found, try a limited rglob substring search using token(s).
    # This is slower; restrict to files and limited matches.
    if token:
        token_low = token.lower()
        matches = []
        for p in images_dir.rglob("*"):
            if p.is_file():
                n = p.name.lower()
                if token_low in n:
                    matches.append(p)
                    if len(matches) >= max_rglob_matches:
                        break
        if matches:
            # Heuristic: prefer files ending with .dcm.png, else choose first
            for m in matches:
                if m.name.lower().endswith(".dcm.png"):
                    return m
            return matches[0]

    # final fallback: if images_dir contains exactly one image file, return it (useful for toy datasets)
    pics = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".dcm.png")]
    if len(pics) == 1:
        return pics[0]

    return None


# ---------------------------
# 1) Prepare IU-Xray (Indiana) from Kaggle — revised to use projections CSV for filename
# ---------------------------
def prepare_iu_xray(kaggle_slug="raddar/chest-xrays-indiana-university"):
    out_base = RAW / "iu_xray_kaggle"
    ok = kaggle_download(kaggle_slug, out_base)
    if not ok:
        print("[IU-XRAY] Skipping automatic IU-Xray prep. Place the folder structure like:")
        print("  data/raw/iu_xray_kaggle/images/images_normalized/*.jpg and the CSV files in the parent dir")
        return

    images_dir, csvs = find_images_dir_and_csvs(out_base)
    if not images_dir:
        print("[IU-XRAY] images directory not found under", out_base)
        alt = list(out_base.rglob("images"))
        if alt:
            print("[IU-XRAY] found possible images dirs (examples):", alt[:3])
        return

    # Identify reports CSV (for text fields) and projections CSV (for filename mapping)
    reports_csv = None
    projections_csv = None
    for p in csvs:
        name = p.name.lower()
        if "report" in name or "reports" in name or "indiana" in name:
            # prefer reports-looking files
            if reports_csv is None:
                reports_csv = p
        if "projection" in name or "projections" in name:
            projections_csv = p

    # heuristics if not found explicitly
    if not reports_csv and csvs:
        # use largest CSV as reports (likely)
        reports_csv = max(csvs, key=lambda p: p.stat().st_size)
        print("[IU-XRAY] No explicit reports CSV found; using largest CSV:", reports_csv)

    if not projections_csv:
        # try to find a second CSV that isn't the reports CSV and has 'file' or 'name' columns by peeking
        for p in csvs:
            if p == reports_csv:
                continue
            try:
                with open(p, newline='', encoding='utf-8', errors='ignore') as f:
                    rdr = csv.reader(f)
                    headers = next(rdr, [])
                    headers_l = [h.lower() for h in headers]
                    if any("file" in h or "filename" in h or "image" in h for h in headers_l):
                        projections_csv = p
                        print("[IU-XRAY] heuristically selected projections CSV:", projections_csv)
                        break
            except Exception:
                continue

    if not reports_csv or not reports_csv.exists():
        print("[IU-XRAY] reports CSV not found automatically; look in", out_base)
        return

    # Build mapping from UID -> filename using projections_csv (preferred)
    uid_to_filename = {}
    if projections_csv and projections_csv.exists():
        try:
            print("[IU-XRAY] Building UID->filename map from", projections_csv)
            with open(projections_csv, newline='', encoding='utf-8', errors='ignore') as fproj:
                reader = csv.DictReader(fproj)
                for i, row in enumerate(reader):
                    # common columns: uid, filename, file, image, Image
                    uid = row.get("uid") or row.get("UID") or row.get("PubID") or row.get("id")
                    fname = row.get("filename") or row.get("Filename") or row.get("file") or row.get("image") or row.get("Image")
                    # sometimes filename may include a path; keep basename
                    if uid and fname:
                        uid_to_filename[str(uid).strip()] = str(fname).strip()
        except Exception as e:
            print("[IU-XRAY] Warning: failed to build mapping from projections CSV:", e)
            uid_to_filename = {}

    out_jsonl = RAW / "iu_xray_images_meta.jsonl"
    print("[IU-XRAY] Writing image meta JSONL to", out_jsonl)

    with open(reports_csv, newline='', encoding='utf-8', errors='ignore') as f_in, open(out_jsonl, "w", encoding="utf-8") as fout:
        reader = csv.DictReader(f_in)
        for i, row in enumerate(reader):
            # primary id for mapping
            uid = row.get("uid", row.get("UID", f"iu_{i}")) or f"iu_{i}"
            # Prefer filename from projections mapping (correct identifier)
            filename = None
            if str(uid) in uid_to_filename:
                filename = uid_to_filename[str(uid)]
            else:
                # fallback: try report CSV's possible filename columns
                filename = row.get("filename") or row.get("FileName") or row.get("file") or row.get("Image") or row.get("image")

            if not filename:
                # try other tokens in row that might indicate file info
                candidate_keys = [k for k in row.keys() if "file" in k.lower() or "image" in k.lower() or "name" in k.lower()]
                for k in candidate_keys:
                    v = row.get(k)
                    if v and len(str(v).strip()) > 0:
                        filename = v
                        break

            if not filename:
                print(f"[IU-XRAY] warning: skipping row {i} (uid={uid}) missing filename")
                continue

            # Resolve path using the robust resolver (ensure resolve_image_path is present in file)
            candidate = resolve_image_path(images_dir, filename)
            if candidate is None or not candidate.exists():
                print("[IU-XRAY] warning: image not found for", filename, "(uid:", uid, ")")
                continue

            findings = row.get("findings", "") or row.get("Finding", "") or ""
            impression = row.get("impression", "") or row.get("Impression", "") or ""
            caption = (findings.strip() + " " + impression.strip()).strip()
            if not caption:
                caption = row.get("Indication", "") or row.get("Problems", "") or "No caption available"

            obj = {
                "id": str(uid),
                "path": str(candidate.resolve()),
                "caption": caption,
                "meta": {
                    "MeSH": row.get("MeSH", ""),
                    "uid": uid,
                    "filename": Path(filename).name,
                    "projections": row.get("projections", "") or row.get("Projection", "")
                }
            }
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("[IU-XRAY] Completed IU-Xray JSONL")


# ---------------------------
# 2) PubMedQA from HuggingFace
# ---------------------------
def prepare_pubmedqa(hf_id="qiaojin/PubMedQA"):
    print("[PubMedQA] Loading from HuggingFace:", hf_id)
    # allow overriding via env var (USER may have decided which config to use)
    preferred = os.environ.get("PUBMEDQA_CONFIG", "").strip()
    tried = []
    configs = [preferred] if preferred else []
    configs += [c for c in ("pqa_artificial", "pqa_labeled",  "pqa_unlabeled") if c not in configs]

    out_jsonl = RAW / "pubmedqa.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        loaded = False
        for cfg in configs:
            if not cfg:
                continue
            try:
                print(f"[PubMedQA] trying config '{cfg}'")
                ds = load_dataset(hf_id, cfg)
                # ds may be a DatasetDict or a Dataset; handle both
                if isinstance(ds, dict) or hasattr(ds, "keys"):
                    # iterate over splits
                    for split_name, split_ds in ds.items():
                        print(f"[PubMedQA] writing split: {split_name} ({len(split_ds)} examples)")
                        for i, ex in enumerate(split_ds):
                            obj = {
                                "id": str(ex.get("pubid", f"pmq_{split_name}_{i}")),
                                "split": split_name,
                                "question": ex.get("question", ""),
                                "context": ex.get("context", ""),
                                "long_answer": ex.get("long_answer", "") or ex.get("long_answer_text", ""),
                                "final_decision": ex.get("final_decision", "") or ex.get("final_decision_label", "")
                            }
                            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                else:
                    # single dataset
                    for i, ex in enumerate(ds):
                        obj = {
                            "id": str(ex.get("pubid", f"pmq_{i}")),
                            "question": ex.get("question", ""),
                            "context": ex.get("context", ""),
                            "long_answer": ex.get("long_answer", "") or ex.get("long_answer_text", ""),
                            "final_decision": ex.get("final_decision", "") or ex.get("final_decision_label", "")
                        }
                        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                loaded = True
                print("[PubMedQA] Done")
                break
            except Exception as e:
                tried.append(cfg)
                print(f"[PubMedQA] config '{cfg}' failed: {e}")
                # continue to try next config
        if not loaded:
            print("[PubMedQA] ERROR: could not load any config. Tried:", tried)
            print("Set environment variable PUBMEDQA_CONFIG to one of: pqa_labeled, pqa_artificial, pqa_unlabeled")
            # leave file empty or remove
            try:
                os.remove(out_jsonl)
            except Exception:
                pass

# ---------------------------
# 3) PubMed abstracts from Kaggle (bonhart/pubmed-abstracts)
# ---------------------------
def prepare_pubmed_abstracts(kaggle_slug="bonhart/pubmed-abstracts"):
    out_base = RAW / "pubmed_abstracts_kaggle"
    ok = kaggle_download(kaggle_slug, out_base)
    if not ok:
        print("[PUBMED ABSTRACTS] Skipping automatic download. Place CSV under data/raw/pubmed_abstracts_kaggle/ and re-run.")
        return

    # find CSV(s)
    csvs = list(out_base.glob("*.csv"))
    if not csvs:
        csvs = list(out_base.rglob("*.csv"))
    if not csvs:
        print("[PUBMED ABSTRACTS] no csv found in", out_base)
        return

    out_jsonl = RAW / "pubmed_abstracts.jsonl"
    print("[PUBMED ABSTRACTS] Writing to", out_jsonl)
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for csv_file in csvs:
            print("[PUBMED ABSTRACTS] processing", csv_file)
            with open(csv_file, newline='', encoding='utf-8', errors='ignore') as f_in:
                reader = csv.DictReader(f_in)
                for i, row in enumerate(reader):
                    texts = []
                    for k, v in row.items():
                        if v and isinstance(v, str) and len(v.strip()) > 10:
                            texts.append(f"{k}: {v.strip()}")
                    text_joined = "\n".join(texts) if texts else ""
                    if not text_joined:
                        continue
                    obj = {
                        "id": str(row.get("id", f"pubmed_abs_{i}")),
                        "text": text_joined,
                        "meta": {"source_file": csv_file.name}
                    }
                    fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("[PUBMED ABSTRACTS] Done")

# ---------------------------
# 4) MedMCQA from HuggingFace -> convert to QA pairs (MCQ -> text QA)
# ---------------------------
def prepare_medmcqa(hf_id="openlifescienceai/medmcqa"):
    print("[MedMCQA] Loading from HuggingFace:", hf_id)
    ds = load_dataset(hf_id, split="train")
    out_jsonl = RAW / "medmcqa_qa.jsonl"
    print("[MedMCQA] Writing to", out_jsonl)
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for i, ex in enumerate(ds):
            qid = ex.get("id", f"medmcqa_{i}")
            question = ex.get("question", "")
            choices = {
                "A": ex.get("opa", "") or ex.get("op1", ""),
                "B": ex.get("opb", "") or ex.get("op2", ""),
                "C": ex.get("opc", "") or ex.get("op3", ""),
                "D": ex.get("opd", "") or ex.get("op4", "")
            }
            cop = ex.get("cop", None)  # correct option index 1,2,3,4
            answer_text = ""
            if cop is not None:
                try:
                    idx = int(cop) - 1
                    key = ["A","B","C","D"][idx]
                    answer_text = choices.get(key, "")
                except Exception:
                    answer_text = ""
            explanation = ex.get("exp", "") or ""
            subject = ex.get("subject_name", "") or ex.get("subject", "")
            topic = ex.get("topic_name", "") or ex.get("topic", "")
            # create a textual prompt style question + options
            q_with_opts = (question.strip() if question else "") + "\n\nOptions:\n"
            for k,v in choices.items():
                q_with_opts += f"{k}. {v}\n"
            obj = {
                "id": str(qid),
                "question": q_with_opts,
                "choices": choices,
                "answer_text": answer_text,
                "explanation": explanation,
                "subject": subject,
                "topic": topic
            }
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("[MedMCQA] Done")

# ---------------------------
# Main runner
# ---------------------------
def main():
    print("=== DATA DOWNLOAD & PREP SCRIPT ===")
    print("Output raw data dir:", RAW)

    # IU-Xray (Kaggle)
    try:
        prepare_iu_xray()
    except Exception as e:
        print("[IU-XRAY ERROR]", e)
        traceback.print_exc()

    # PubMedQA (HF)
    try:
        prepare_pubmedqa()
    except Exception as e:
        print("[PubMedQA ERROR]", e)
        traceback.print_exc()

    # PubMed abstracts (Kaggle)
    try:
        prepare_pubmed_abstracts()
    except Exception as e:
        print("[PUBMED ABSTRACTS ERROR]", e)
        traceback.print_exc()

    # MedMCQA (HF)
    try:
        prepare_medmcqa()
    except Exception as e:
        print("[MedMCQA ERROR]", e)
        traceback.print_exc()

    print("=== DONE. Check files under data/raw/ ===")

if __name__ == "__main__":
    main()
