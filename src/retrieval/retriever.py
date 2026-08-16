"""Multimodal retrieval over the Chroma index.

Two vector spaces are in play and they are deliberately kept apart:

  * ``med_text``   - MedEmbed (768-d) over chunked clinical documents, fused
    with BM25;
  * ``med_images`` - BiomedCLIP (512-d), a *shared* image/text space, so a text
    query and a chest radiograph can both be matched against indexed images.

The previous implementation queried the 512-d image collection with a 768-d
text-encoder vector, caught the resulting dimension error and retried - the two
spaces are unrelated, so cross-modal search could never have worked.

An image query reaches the text corpus through a bridge: the reports of the
nearest images are used as text queries against ``med_text``. That is what
makes "here is an X-ray, what does the literature say" answerable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import chromadb

from src.config import COLLECTIONS, PATHS, RETRIEVAL
from src.embeddings.image_embedder import ImageEmbedder, ImageLike
from src.embeddings.text_embedder import TextEmbedder


@dataclass
class RetrievedItem:
    id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)
    modality: str = "text"
    retrievers: List[str] = field(default_factory=list)

    @property
    def doc_id(self) -> str:
        return str(self.metadata.get("doc_id") or self.id)

    @property
    def source(self) -> str:
        return str(self.metadata.get("source") or self.modality)


@dataclass
class RetrievalResult:
    query: Optional[str]
    text_items: List[RetrievedItem] = field(default_factory=list)
    image_items: List[RetrievedItem] = field(default_factory=list)
    bridge_queries: List[str] = field(default_factory=list)

    def __iter__(self):
        """Backwards compatibility with ``text_results, image_results = retrieve(q)``."""
        return iter((self.text_items, self.image_items))


def _rrf(
    rankings: Sequence[Sequence[str]],
    weights: Optional[Sequence[float]] = None,
    k: int = RETRIEVAL.rrf_k,
) -> Dict[str, float]:
    """Weighted reciprocal rank fusion over several ranked id lists."""
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    fused: Dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (k + rank + 1)
    return fused


class MultimodalRetriever:
    def __init__(
        self,
        persist_dir=None,
        top_k: int = RETRIEVAL.top_k,
        text_embedder: Optional[TextEmbedder] = None,
        image_embedder: Optional[ImageEmbedder] = None,
        hybrid: bool = RETRIEVAL.hybrid,
        rerank: Optional[bool] = None,
    ):
        self.persist_dir = str(persist_dir or PATHS.chroma)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.top_k = top_k

        self.text_collection = self._get_collection(COLLECTIONS.text)
        self.image_collection = self._get_collection(COLLECTIONS.images)

        self._text_embedder = text_embedder
        self._image_embedder = image_embedder

        self.bm25 = None
        if hybrid:
            from src.retrieval.bm25_index import BM25Index

            self.bm25 = BM25Index.load()
            if self.bm25 is None:
                print("[retriever] no BM25 index found - dense retrieval only "
                      "(build one with: python scripts/build_index.py --bm25)")

        self._reranker = None
        self.rerank = RETRIEVAL.rerank if rerank is None else rerank

    @property
    def reranker(self):
        """Loaded lazily - the cross-encoder is dead weight when rerank is off."""
        if self._reranker is None:
            from src.retrieval.reranker import CrossEncoderReranker

            self._reranker = CrossEncoderReranker()
        return self._reranker

    def _get_collection(self, name: str):
        try:
            return self.client.get_collection(name)
        except Exception as exc:
            raise RuntimeError(
                f"Chroma collection '{name}' not found at {self.persist_dir}. "
                f"Build the index first: python scripts/build_index.py --all"
            ) from exc

    @property
    def text_embedder(self) -> TextEmbedder:
        if self._text_embedder is None:
            self._text_embedder = TextEmbedder()
        return self._text_embedder

    @property
    def image_embedder(self) -> ImageEmbedder:
        if self._image_embedder is None:
            self._image_embedder = ImageEmbedder()
        return self._image_embedder

    # ------------------------------------------------------------- helpers

    @staticmethod
    def _unpack(results: dict, modality: str, retriever: str) -> List[RetrievedItem]:
        """Turn a single-query Chroma response into RetrievedItem objects."""
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0] or [""] * len(ids)
        metas = (results.get("metadatas") or [[]])[0] or [{}] * len(ids)
        dists = (results.get("distances") or [[]])[0] or [None] * len(ids)

        items = []
        for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
            # Collections use cosine space, so similarity = 1 - distance.
            score = 1.0 - float(dist) if dist is not None else 0.0
            items.append(
                RetrievedItem(
                    id=str(doc_id),
                    text=doc or "",
                    score=score,
                    metadata=dict(meta or {}),
                    modality=modality,
                    retrievers=[retriever],
                )
            )
        return items

    def _fetch(self, ids: Sequence[str]) -> Dict[str, RetrievedItem]:
        if not ids:
            return {}
        got = self.text_collection.get(ids=list(ids), include=["documents", "metadatas"])
        out = {}
        for doc_id, doc, meta in zip(got.get("ids") or [], got.get("documents") or [], got.get("metadatas") or []):
            out[str(doc_id)] = RetrievedItem(
                id=str(doc_id), text=doc or "", score=0.0, metadata=dict(meta or {}), modality="text"
            )
        return out

    # ------------------------------------------------------------ text side

    def search_text(
        self,
        queries,
        top_k: Optional[int] = None,
        candidate_k: int = RETRIEVAL.candidate_k,
        query_weights: Optional[Sequence[float]] = None,
    ) -> List[RetrievedItem]:
        """Hybrid dense + BM25 search over the document corpus.

        Several queries can be supplied (the question plus bridge reports from
        an image). The first carries full weight and the rest are down-weighted,
        so a secondary query cannot outvote the one the user actually asked.
        """
        if isinstance(queries, str):
            queries = [queries]
        queries = [q for q in queries if q and q.strip()]
        if not queries:
            return []
        top_k = top_k or self.top_k
        if query_weights is None:
            query_weights = [1.0] + [RETRIEVAL.secondary_query_weight] * (len(queries) - 1)
        elif len(query_weights) != len(queries):
            raise ValueError(f"got {len(query_weights)} weights for {len(queries)} queries")

        pool: Dict[str, RetrievedItem] = {}
        rankings: List[List[str]] = []
        weights: List[float] = []

        embeddings = self.text_embedder.embed(queries)
        dense = self.text_collection.query(
            query_embeddings=embeddings.tolist(),
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )
        for row in range(len(queries)):
            single = {key: [(dense.get(key) or [[]])[row]] for key in ("ids", "documents", "metadatas", "distances")}
            items = self._unpack(single, "text", "dense")
            rankings.append([item.id for item in items])
            weights.append(query_weights[row] * RETRIEVAL.dense_weight)
            for item in items:
                pool.setdefault(item.id, item)

        if self.bm25 is not None:
            for row, query in enumerate(queries):
                hits = self.bm25.search(query, k=candidate_k)
                rankings.append([doc_id for doc_id, _ in hits])
                weights.append(query_weights[row] * RETRIEVAL.sparse_weight)
                missing = [doc_id for doc_id, _ in hits if doc_id not in pool]
                for doc_id, item in self._fetch(missing).items():
                    pool[doc_id] = item
                for doc_id, _ in hits:
                    if doc_id in pool and "bm25" not in pool[doc_id].retrievers:
                        pool[doc_id].retrievers.append("bm25")

        fused = _rrf(rankings, weights)
        ranked = sorted(pool.values(), key=lambda it: fused.get(it.id, 0.0), reverse=True)
        for item in ranked:
            item.score = fused.get(item.id, 0.0)

        # Keep at most one chunk per source document so the context is diverse.
        # When reranking, keep a deeper pool first: the cross-encoder can only
        # promote documents that fusion put in front of it.
        limit = max(top_k, RETRIEVAL.rerank_candidates) if self.rerank else top_k
        seen_docs, deduped = set(), []
        for item in ranked:
            if item.doc_id in seen_docs:
                continue
            seen_docs.add(item.doc_id)
            deduped.append(item)
            if len(deduped) >= limit:
                break

        if self.rerank and deduped:
            # Rerank against the primary query only; the bridge reports are
            # supporting evidence, not what the user asked.
            return self.reranker.rerank(queries[0], deduped, top_k=top_k)
        return deduped[:top_k]

    # ----------------------------------------------------------- image side

    def _query_images(self, vector, top_k, where, retriever_name) -> List[RetrievedItem]:
        results = self.image_collection.query(
            query_embeddings=[vector.tolist()],
            n_results=top_k or self.top_k,
            include=["documents", "metadatas", "distances"],
            **({"where": where} if where else {}),
        )
        return self._unpack(results, "image", retriever_name)

    def search_images_by_text(
        self, query: str, top_k: Optional[int] = None, where: Optional[dict] = None
    ) -> List[RetrievedItem]:
        """``where`` is a Chroma metadata filter, e.g. {"split": "test"} to
        restrict evaluation to studies held out of image-encoder fine-tuning."""
        return self._query_images(self.image_embedder.embed_text(query), top_k, where, "clip-text")

    def search_images_by_image(
        self, image: ImageLike, top_k: Optional[int] = None, where: Optional[dict] = None
    ) -> List[RetrievedItem]:
        return self._query_images(self.image_embedder.embed_image(image), top_k, where, "clip-image")

    # -------------------------------------------------------------- combined

    def retrieve(
        self,
        question: Optional[str] = None,
        image: Optional[ImageLike] = None,
        top_k: Optional[int] = None,
    ) -> RetrievalResult:
        """Retrieve for a text question, an image, or both."""
        if not question and image is None:
            raise ValueError("retrieve() needs a question, an image, or both")
        top_k = top_k or self.top_k

        image_items: List[RetrievedItem] = []
        if image is not None:
            image_items = self.search_images_by_image(image, top_k=top_k)
        elif question:
            image_items = self.search_images_by_text(question, top_k=top_k)

        text_queries: List[str] = [question] if question else []
        bridge_queries: List[str] = []
        if image is not None:
            # Bridge from the image space into the text corpus using the
            # reports attached to the closest cases.
            for item in image_items[: RETRIEVAL.image_bridge_reports]:
                report = " ".join((item.text or "").split())
                if report:
                    bridge_queries.append(report[:600])
            text_queries.extend(bridge_queries)

        text_items = self.search_text(text_queries, top_k=top_k) if text_queries else []
        return RetrievalResult(
            query=question,
            text_items=text_items,
            image_items=image_items,
            bridge_queries=bridge_queries,
        )
