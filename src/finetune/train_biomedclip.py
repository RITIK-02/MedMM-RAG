"""Contrastive fine-tuning of BiomedCLIP on IU-Xray image/report pairs.

Zero-shot BiomedCLIP is trained on PMC figure-caption pairs, which is a
different distribution from chest radiographs paired with structured
radiology reports. On our findings benchmark it scores precision@10 = 0.176,
strong on gross findings (cardiomegaly 1.0) and near zero on subtle ones
(atelectasis 0.0). We have 7,466 in-domain pairs sitting unused; this adapts
the encoder to them.

    python -m src.finetune.train_biomedclip --epochs 10
    sbatch slurm/finetune_clip.sbatch --epochs 10

Three details specific to this dataset:

* Splits are by study uid (src/data/splits.py). Frontal and lateral views of
  one study share a report, so an image-level split leaks.
* No horizontal flip. Laterality is diagnostic on a chest film - mirroring an
  image turns a left pleural effusion into a right one while keeping the
  report that says "left".
* Duplicate reports are masked out of the contrastive loss. Hundreds of IU
  studies read "No acute cardiopulmonary abnormality", so the standard
  in-batch-negatives assumption is violated: those are false negatives, and
  training against them teaches the model to separate identical texts.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import MODELS, PATHS, device as default_device
from src.data.splits import load_image_entries, partition, summarise


def clinical_text(report: str) -> str:
    """FINDINGS + IMPRESSION only; drop indication, comparison and MeSH tails."""
    parts = []
    for section in ("FINDINGS", "IMPRESSION"):
        match = re.search(
            rf"{section}:(.*?)(?=(?:INDICATION|COMPARISON|FINDINGS|IMPRESSION|PROBLEMS|MeSH):|$)", report
        )
        if match and match.group(1).strip():
            parts.append(match.group(1).strip())
    text = " ".join(parts) if parts else report
    text = re.sub(r"\bXXXX\b", "", text)
    return " ".join(text.split())


class PairDataset(Dataset):
    def __init__(self, entries: List[dict], preprocess, train: bool):
        self.entries = entries
        self.preprocess = preprocess
        self.train = train

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int):
        entry = self.entries[index]
        image = Image.open(entry["path"]).convert("RGB")
        text = clinical_text(entry.get("caption") or "")
        return self.preprocess(image), text, entry["uid"]


def build_transforms(preprocess_train, preprocess_val, augment: bool):
    """open_clip's train transform includes flips/crops we do not want here."""
    if not augment:
        return preprocess_val
    from torchvision import transforms

    # Keep geometry conservative: small scale jitter and rotation only.
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            transforms.RandomRotation(5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            *[t for t in preprocess_val.transforms if not isinstance(t, (transforms.Resize, transforms.CenterCrop))],
        ]
    )


def collate(batch):
    images = torch.stack([b[0] for b in batch])
    return images, [b[1] for b in batch], [b[2] for b in batch]


def contrastive_loss(image_features, text_features, logit_scale, texts: List[str]) -> torch.Tensor:
    """Symmetric InfoNCE with duplicate-text pairs masked out.

    Two studies with the identical report are not negatives of each other;
    counting them as such is a false-negative signal that this corpus produces
    in bulk.
    """
    logits = logit_scale * image_features @ text_features.t()
    batch = logits.shape[0]
    targets = torch.arange(batch, device=logits.device)

    duplicate = torch.zeros_like(logits, dtype=torch.bool)
    by_text: dict = {}
    for i, text in enumerate(texts):
        by_text.setdefault(text, []).append(i)
    for indices in by_text.values():
        if len(indices) > 1:
            idx = torch.tensor(indices, device=logits.device)
            duplicate[idx[:, None], idx[None, :]] = True
    duplicate[targets, targets] = False        # keep the true diagonal
    logits = logits.masked_fill(duplicate, float("-inf"))

    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))


@torch.no_grad()
def evaluate(model, tokenizer, loader, device, autocast_dtype) -> dict:
    """Study-level text->image retrieval over the whole split."""
    model.eval()
    image_features, texts, uids = [], [], []
    for images, batch_texts, batch_uids in loader:
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=device.startswith("cuda")):
            features = model.encode_image(images.to(device))
        image_features.append(F.normalize(features.float(), dim=-1).cpu())
        texts.extend(batch_texts)
        uids.extend(batch_uids)
    image_features = torch.cat(image_features)

    text_features = []
    for start in range(0, len(texts), 64):
        tokens = tokenizer(texts[start : start + 64]).to(device)
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=device.startswith("cuda")):
            features = model.encode_text(tokens)
        text_features.append(F.normalize(features.float(), dim=-1).cpu())
    text_features = torch.cat(text_features)

    sims = text_features @ image_features.t()
    uid_array = np.array(uids)
    ranks = []
    for row in range(sims.shape[0]):
        order = torch.argsort(sims[row], descending=True).numpy()
        correct = uid_array[order] == uid_array[row]
        ranks.append(int(np.argmax(correct)) + 1)      # any view of the study counts
    ranks = np.array(ranks)
    return {
        "recall@1": float((ranks <= 1).mean()),
        "recall@5": float((ranks <= 5).mean()),
        "recall@10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--output", default=str(PATHS.root / "outputs" / "biomedclip_iu"))
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = default_device()
    autocast_dtype = torch.bfloat16

    import open_clip

    model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(MODELS.clip_encoder)
    tokenizer = open_clip.get_tokenizer(MODELS.clip_encoder)
    model.to(device)

    parts = partition(load_image_entries())
    print(summarise(parts))

    train_tf = build_transforms(preprocess_train, preprocess_val, not args.no_augment)
    loaders = {
        "train": DataLoader(
            PairDataset(parts["train"], train_tf, True), batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, collate_fn=collate, drop_last=True, pin_memory=True,
        ),
        "val": DataLoader(
            PairDataset(parts["val"], preprocess_val, False), batch_size=args.batch_size,
            num_workers=args.workers, collate_fn=collate, pin_memory=True,
        ),
        "test": DataLoader(
            PairDataset(parts["test"], preprocess_val, False), batch_size=args.batch_size,
            num_workers=args.workers, collate_fn=collate, pin_memory=True,
        ),
    }

    baseline = {name: evaluate(model, tokenizer, loaders[name], device, autocast_dtype) for name in ("val", "test")}
    print(f"zero-shot  val {baseline['val']}\nzero-shot test {baseline['test']}\n")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = max(1, args.epochs * len(loaders["train"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            step / max(1, args.warmup_steps)
            if step < args.warmup_steps
            else 0.5 * (1 + math.cos(math.pi * (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)))
        ),
    )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_mrr, best_epoch, history = baseline["val"]["mrr"], -1, []

    for epoch in range(args.epochs):
        model.train()
        running, batches = 0.0, 0
        for images, texts, _ in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            tokens = tokenizer(texts).to(device)
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=device.startswith("cuda")):
                image_features, text_features, logit_scale = model(images.to(device), tokens)
            loss = contrastive_loss(
                F.normalize(image_features.float(), dim=-1),
                F.normalize(text_features.float(), dim=-1),
                logit_scale.float(),
                texts,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():           # keep temperature in CLIP's usual range
                model.logit_scale.clamp_(0, math.log(100))
            running += loss.item()
            batches += 1

        val = evaluate(model, tokenizer, loaders["val"], device, autocast_dtype)
        history.append({"epoch": epoch, "loss": running / max(batches, 1), **val})
        marker = ""
        if val["mrr"] > best_mrr:
            best_mrr, best_epoch, marker = val["mrr"], epoch, "  <- best"
            torch.save(model.state_dict(), out_dir / "biomedclip_iu.pt")
        print(f"epoch {epoch:>2}  loss {running / max(batches, 1):.4f}  "
              f"val R@1 {val['recall@1']:.3f}  R@10 {val['recall@10']:.3f}  MRR {val['mrr']:.3f}{marker}")

    if best_epoch < 0:
        print("\nno epoch beat the zero-shot model on val; keeping the zero-shot encoder")
        summary = {"baseline": baseline, "history": history, "best_epoch": None, "test": baseline["test"]}
    else:
        model.load_state_dict(torch.load(out_dir / "biomedclip_iu.pt", map_location=device))
        test = evaluate(model, tokenizer, loaders["test"], device, autocast_dtype)
        print(f"\nbest epoch {best_epoch}")
        print(f"test zero-shot  {baseline['test']}")
        print(f"test fine-tuned {test}")
        summary = {"baseline": baseline, "history": history, "best_epoch": best_epoch, "test": test}

    (out_dir / "training_summary.json").write_text(json.dumps({"config": vars(args), **summary}, indent=2))
    print(f"\nsaved to {out_dir}")
    print(f"use it with: MEDRAG_CLIP_CHECKPOINT={out_dir / 'biomedclip_iu.pt'}")


if __name__ == "__main__":
    main()
