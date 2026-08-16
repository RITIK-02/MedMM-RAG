"""Cross-encoder reranking of fused retrieval candidates.

A bi-encoder scores query and document independently, so it can only measure
whether they live in similar regions of a vector space. A cross-encoder reads
the pair together and can judge actual relevance, at the cost of one forward
pass per candidate - fine for reranking 30, impossible for scoring 350k.

The default is `ncbi/MedCPT-Cross-Encoder`, trained on PubMed search logs, so
it is domain-matched rather than a generic MS-MARCO model.

Whether this is worth its latency is an empirical question, and the answer
depends on the benchmark: on question->its-own-abstract retrieval the fused
ranking is already at recall@10 = 1.000 and there is nothing to gain. Judge it
on `eval_retrieval.py --benchmark findings_text`, where relevance is
many-to-one and queries are not lifted from the documents.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch

from src.config import RETRIEVAL, device as default_device


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = RETRIEVAL.reranker_model,
        device: Optional[str] = None,
        max_length: int = 512,
        fp16: Optional[bool] = None,
    ):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or default_device()
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        if fp16 is None:
            fp16 = self.device.startswith("cuda")
        if fp16:
            self.model = self.model.half()
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score(self, query: str, documents: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Relevance logit for each (query, document) pair."""
        if not documents:
            return np.zeros((0,), dtype=np.float32)

        scores = []
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            encoded = self.tokenizer(
                [query] * len(batch),
                list(batch),
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**encoded).logits
            # Single-logit regression heads (MedCPT) vs 2-way classifiers.
            values = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
            scores.append(values.float().cpu().numpy())
        return np.concatenate(scores)

    def rerank(self, query: str, items: List, top_k: Optional[int] = None, batch_size: int = 32) -> List:
        """Reorder RetrievedItem objects in place of their fused ranking."""
        if not items or not query.strip():
            return items[:top_k] if top_k else items

        scores = self.score(query, [item.text for item in items], batch_size=batch_size)
        order = np.argsort(-scores)
        reranked = []
        for rank, index in enumerate(order):
            item = items[int(index)]
            item.score = float(scores[int(index)])
            if "rerank" not in item.retrievers:
                item.retrievers.append("rerank")
            reranked.append(item)
            if top_k and len(reranked) >= top_k:
                break
        return reranked
