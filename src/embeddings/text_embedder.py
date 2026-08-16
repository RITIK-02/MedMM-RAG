"""Dense text encoder for the document corpus (PubMedBERT, 768-d).

Vectors are L2-normalised so that Chroma's cosine space behaves as expected;
the index is created with ``hnsw:space=cosine`` to match.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from src.config import INDEXING, MODELS, device as default_device


class TextEmbedder:
    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        tokenizer: Optional[object] = None,
        model_name: str = MODELS.text_encoder,
        device: Optional[str] = None,
        fp16: Optional[bool] = None,
    ):
        """
        TextEmbedder()                                  # default PubMedBERT
        TextEmbedder(model_name="dmis-lab/biobert-...")  # another HF encoder
        TextEmbedder(model=model_obj, tokenizer=tok)     # preloaded objects
        """
        if model is None or tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self.model = AutoModel.from_pretrained(model_name)
        else:
            self.model = model
            self.tokenizer = tokenizer

        self.device = device or default_device()
        self.fp16 = self.device.startswith("cuda") if fp16 is None else fp16
        if self.fp16:
            self.model = self.model.half()

        self.model.to(self.device)
        self.model.eval()

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)

    @torch.no_grad()
    def embed(
        self,
        texts: List[str],
        batch_size: int = INDEXING.text_batch_size,
        max_length: int = INDEXING.max_length,
        pooling: str = "mean",
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode a list of texts. Returns float32 (N, D).

        pooling: "mean" (default), "cls" or "pooler".
        """
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        all_embs = []
        iters = math.ceil(n / batch_size)
        rng = range(iters)
        if show_progress:
            rng = tqdm(rng, desc="Embedding texts", leave=False)

        for i in rng:
            batch_texts = texts[i * batch_size : min(n, (i + 1) * batch_size)]
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            outputs = self.model(**enc)

            if pooling == "pooler" and getattr(outputs, "pooler_output", None) is not None:
                emb = outputs.pooler_output
            elif pooling == "cls":
                emb = outputs.last_hidden_state[:, 0, :]
            else:
                last = outputs.last_hidden_state                     # (B, L, H)
                mask = enc["attention_mask"].unsqueeze(-1).to(last.dtype)
                emb = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

            all_embs.append(emb.float().cpu())

        out = torch.cat(all_embs, dim=0).numpy().astype(np.float32)
        return self._normalize(out) if normalize else out

    def embed_text(self, text: str, **kwargs) -> np.ndarray:
        """Encode a single string into a 1-D float32 vector."""
        if not isinstance(text, str):
            raise TypeError(f"embed_text expects a string, got {type(text)}")
        return self.embed([text], **kwargs).reshape(-1)

    # Aliases that make the calling code read clearly at the two call sites.
    def embed_query(self, text: str, **kwargs) -> np.ndarray:
        return self.embed_text(text, **kwargs)

    def embed_documents(self, texts: Iterable[str], **kwargs) -> np.ndarray:
        return self.embed(list(texts), **kwargs)
