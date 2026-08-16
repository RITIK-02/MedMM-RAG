"""
Build a unified text corpus for Chroma / RAG.

Reads (if present):
  - data/raw/iu_xray_images_meta.jsonl         (fields: id, path, caption, meta)
  - data/raw/pubmedqa.jsonl                    (fields: id, question, context, long_answer, final_decision)
  - data/raw/pubmed_abstracts.jsonl            (fields: id, text, meta)
  - data/raw/medmcqa_qa.jsonl                  (fields: id, question, choices, answer_text, explanation, subject, topic)

Writes:
  - data/processed/text_corpus.jsonl
    each line: {"id","text","source","origin_id","meta"}
"""

import json
import re
import sys
from pathlib import Path
import hashlib
import argparse
import itertools

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import INDEXING, PATHS  # noqa: E402

# Anchored to the repository, not to the shell's cwd, so the script produces the
# same corpus wherever it is launched from (Slurm jobs start elsewhere).
ROOT = PATHS.root
RAW = PATHS.raw
PROCESSED = PATHS.processed
PROCESSED.mkdir(parents=True, exist_ok=True)

DEFAULT_MAX_CHARS = 4000  # truncate very long docs to this length (configurable)

def file_exists(p: Path):
    return p.exists() and p.is_file()

def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                print(f"[WARN] failed to parse line {i} in {path}: {e}")

def norm_text(s: str):
    if s is None:
        return ""
    # simple normalization: strip, collapse spaces, replace weird whitespace
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = " ".join(s.split())
    return s.strip()

def text_id_from_source(source: str, origin_id: str, counter: int):
    # ensure uniqueness, but readable
    return f"{source}_{origin_id}_{counter}"

def short_hash(s: str, length=8):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:length]

def dedupe_and_write(items_iter, out_path: Path, max_chars=DEFAULT_MAX_CHARS):
    seen = set()
    count = 0
    written = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for item in items_iter:
            count += 1
            txt = item.get("text", "") or item.get("caption", "") or item.get("context", "") or ""
            txt = norm_text(txt)
            if not txt:
                continue
            if max_chars and len(txt) > max_chars:
                txt = txt[:max_chars] + " ... (truncated)"
            # dedupe by SHA256 of normalized text
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            out_obj = {
                "id": item.get("id") or f"auto_{short_hash(txt)}",
                "text": txt,
                "source": item.get("source", "unknown"),
                "origin_id": item.get("origin_id", None),
                "meta": item.get("meta", {})
            }
            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            written += 1
    return count, written

def iter_from_iu_xray(path: Path):
    if not file_exists(path):
        print(f"[SKIP] IU-Xray meta not found at {path}")
        return
    counter = 0
    seen_uids = set()
    for rec in load_jsonl(path):
        counter += 1
        # The image metadata holds one row per projection; a study's report is
        # the same for every view, so emit it once, keyed by study uid.
        uid = (rec.get("meta") or {}).get("uid") or rec.get("id") or f"iu_{counter}"
        if uid in seen_uids:
            continue
        seen_uids.add(uid)
        caption = ""
        # combine caption fields (caption may exist, else try findings/impression from meta)
        if rec.get("caption"):
            caption = rec.get("caption")
        else:
            meta = rec.get("meta", {})
            findings = meta.get("findings") or rec.get("findings") or ""
            impression = meta.get("impression") or rec.get("impression") or ""
            caption = " ".join([c for c in [findings, impression] if c])
        if not caption:
            # fall back to other metadata fields if present
            caption = rec.get("meta", {}).get("Problems") or rec.get("meta", {}).get("Indication") or ""
        if not caption:
            # skip if no textual info
            continue
        # Drop the per-view prefix ("Frontal view. ") - it belongs to the image
        # entry, not to the study's report.
        caption = re.sub(r"^\s*\w+ view\.\s*", "", caption)

        # PROBLEMS: and MeSH: are curators' annotation labels, not report prose.
        # Leaving them in the indexed text lets a lexical retriever answer any
        # finding query by string-matching the label, which both flatters the
        # benchmark and pollutes the passages the generator reads. Strip them
        # from the text only: the image metadata already carries them verbatim
        # (semicolon-separated), and re-parsing the caption instead would hand
        # back a comma-joined string that ground-truth splitting cannot read.
        # Same reasoning as keeping PubMedQA questions out of their documents.
        caption = re.sub(r"\s*(?:PROBLEMS|MeSH):.*$", "", caption).strip()
        if not caption:
            continue

        meta = dict(rec.get("meta") or {})
        yield {
            "id": f"iu_text_{uid}",
            "text": caption,
            "source": "iu_xray_reports",
            "origin_id": uid,
            "meta": meta,
        }

def iter_from_pubmedqa(path: Path):
    if not file_exists(path):
        print(f"[SKIP] PubMedQA not found at {path}")
        return

    def extract_text_from_context_field(ctx):
        """Normalize many possible shapes of the `context` field."""
        if ctx is None:
            return ""
        # If it's already a string
        if isinstance(ctx, str):
            return ctx
        # If it's a list of strings or list of dicts
        if isinstance(ctx, (list, tuple)):
            parts = []
            for e in ctx:
                if isinstance(e, str):
                    parts.append(e)
                elif isinstance(e, dict):
                    # try to find long text fields in the dict
                    # common key: 'text' or 'abstract' or 'contexts'
                    if "contexts" in e and isinstance(e["contexts"], (list, tuple)):
                        parts.extend([c for c in e["contexts"] if isinstance(c, str)])
                    else:
                        # join all string-like values
                        for v in e.values():
                            if isinstance(v, str):
                                parts.append(v)
                else:
                    # fallback to str conversion
                    parts.append(str(e))
            return " ".join(parts)
        # If it's a dict, try common nested forms
        if isinstance(ctx, dict):
            # PubMedQA often has {"contexts": [...], "labels": [...], ...}
            if "contexts" in ctx and isinstance(ctx["contexts"], (list, tuple)):
                return " ".join([c for c in ctx["contexts"] if isinstance(c, str)])
            # Otherwise join string values
            parts = []
            for v in ctx.values():
                if isinstance(v, str):
                    parts.append(v)
                elif isinstance(v, (list, tuple)):
                    parts.extend([x for x in v if isinstance(x, str)])
            return " ".join(parts)
        # Fallback
        return str(ctx)

    for rec in load_jsonl(path):
        pid = rec.get("id") or rec.get("pubid") or rec.get("pub_id") or rec.get("pmid") or f"pmq_{short_hash(json.dumps(rec)[:100])}"
        parts = []
        # context can be string, dict (with 'contexts'), or other shapes
        ctx = rec.get("context")
        ctx_text = extract_text_from_context_field(ctx)
        if ctx_text:
            parts.append(ctx_text)

        # long_answer may be str
        if rec.get("long_answer"):
            parts.append(rec.get("long_answer"))

        text = " ".join([p for p in parts if p])
        if not text:
            continue

        # The question is deliberately NOT part of the indexed text. A retrieval
        # corpus should hold knowledge, not the queries: embedding the question
        # into its own document makes question-based retrieval look far better
        # than it is. It is kept in metadata instead, which gives us a clean
        # 211k-query benchmark for scripts/eval_retrieval.py.
        meta = {"final_decision": rec.get("final_decision", "")}
        if rec.get("question"):
            meta["question"] = rec["question"]

        yield {
            "id": f"pubmedqa_{pid}",
            "text": text,
            "source": "pubmedqa",
            "origin_id": pid,
            "meta": meta,
        }

def iter_from_pubmed_abstracts(path: Path):
    if not file_exists(path):
        print(f"[SKIP] PubMed abstracts not found at {path}")
        return
    for rec in load_jsonl(path):
        pid = rec.get("id") or f"pubabs_{short_hash(json.dumps(rec)[:80])}"
        txt = rec.get("text") or rec.get("abstract") or ""
        if not txt:
            # some rows may have many short columns; try to join long ones
            joined = []
            for k, v in (rec.get("meta", {}) or {}).items():
                if isinstance(v, str) and len(v) > 30:
                    joined.append(f"{k}: {v}")
            txt = "\n".join(joined)
        if not txt:
            continue
        yield {
            "id": f"pubabs_{pid}",
            "text": txt,
            "source": "pubmed_abstracts",
            "origin_id": pid,
            "meta": rec.get("meta", {})
        }

def iter_from_medmcqa(path: Path):
    if not file_exists(path):
        print(f"[SKIP] MedMCQA not found at {path}")
        return
    for rec in load_jsonl(path):
        mid = rec.get("id") or f"medmcqa_{short_hash(json.dumps(rec)[:80])}"
        # prefer explanation text; else use question+options
        explanation = rec.get("explanation") or rec.get("exp") or rec.get("answer_text") or ""
        q = rec.get("question", "")
        if explanation and len(explanation) > 10:
            txt = f"{q}\n\nExplanation: {explanation}"
        else:
            # construct options text
            choices = rec.get("choices") or {}
            opts = []
            for k in ["A","B","C","D"]:
                v = choices.get(k) if isinstance(choices, dict) else None
                if not v:
                    # some versions use opa/opb/opc/opd keys
                    v = rec.get(f"op{'' if k=='A' else k.lower()}", "")
                if v:
                    opts.append(f"{k}. {v}")
            txt = q + ("\n\n" + "\n".join(opts) if opts else "")
        if not txt or len(txt.strip()) < 5:
            continue
        yield {
            "id": f"medmcqa_{mid}",
            "text": txt,
            "source": "medmcqa",
            "origin_id": mid,
            "meta": {"subject": rec.get("subject", rec.get("subject_name")), "topic": rec.get("topic", rec.get("topic_name"))}
        }

def main(args):
    out_path = Path(args.out)
    keep = {s.strip() for s in args.sources.split(",") if s.strip()}
    print("Output:", out_path)
    print("Sources kept:", ", ".join(sorted(keep)))
    iterators = []

    iu_path = RAW / "iu_xray_images_meta.jsonl"
    pubmedqa_path = RAW / "pubmedqa.jsonl"
    pubabs_path = RAW / "pubmed_abstracts.jsonl"
    medmcqa_path = RAW / "medmcqa_qa.jsonl"

    # Add iterators in order of priority (radiology reports first). MedMCQA is
    # off by default: 183k multiple-choice exam items used to swamp the index,
    # so retrieval answered clinical questions with test trivia.
    available = {
        "iu_xray_reports": lambda: iter_from_iu_xray(iu_path),
        "pubmedqa": lambda: iter_from_pubmedqa(pubmedqa_path),
        "medmcqa": lambda: iter_from_medmcqa(medmcqa_path),
        "pubmed_abstracts": lambda: iter_from_pubmed_abstracts(pubabs_path),
    }
    unknown = keep - set(available)
    if unknown:
        raise SystemExit(f"Unknown source(s): {sorted(unknown)}. Choose from {sorted(available)}")
    for name, factory in available.items():
        if name in keep:
            iterators.append(factory())

    # chain them
    chained = itertools.chain(*iterators)

    # wrap each record to ensure fields present and a consistent id
    def wrapped_iter():
        for rec in chained:
            # unify fields
            text = rec.get("text") or rec.get("caption") or ""
            text = norm_text(text)
            if not text:
                continue
            # ensure id uniqueness
            rid = rec.get("id") or f"{rec.get('source','unknown')}_{short_hash(text)}"
            yield {
                "id": rid,
                "text": text,
                "source": rec.get("source", "unknown"),
                "origin_id": rec.get("origin_id", None),
                "meta": rec.get("meta", {})
            }

    total_seen, total_written = dedupe_and_write(wrapped_iter(), out_path, max_chars=args.max_chars)
    print(f"Processed items (iterated): approx {total_seen}; written (deduped) = {total_written}")
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS,
                        help=f"truncate long documents to this many chars (default {DEFAULT_MAX_CHARS})")
    parser.add_argument("--sources", default=",".join(INDEXING.sources),
                        help="comma-separated subset of: iu_xray_reports, pubmedqa, "
                             "medmcqa, pubmed_abstracts")
    parser.add_argument("--out", default=str(PATHS.text_corpus), help="output JSONL path")
    args = parser.parse_args()
    main(args)
