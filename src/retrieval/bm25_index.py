"""Sparse lexical index (BM25) used alongside dense retrieval.

Dense biomedical encoders miss exact clinical tokens - drug names, laterality,
scores like "Kerley B lines". BM25 catches those, and the two rankings are
fused with reciprocal rank fusion in the retriever.

The index is built from the contents of the Chroma text collection so chunk ids
stay aligned between the two retrievers by construction.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from tqdm.auto import tqdm

from src.config import COLLECTIONS, PATHS


class BM25Index:
    def __init__(self, retriever, ids: Sequence[str]):
        self.retriever = retriever
        self.ids = list(ids)

    # ---------------------------------------------------------------- build

    @classmethod
    def build_from_chroma(cls, client, collection_name: str = COLLECTIONS.text, page: int = 20000) -> "BM25Index":
        import bm25s

        collection = client.get_collection(collection_name)
        total = collection.count()
        ids: List[str] = []
        texts: List[str] = []
        offset = 0
        with tqdm(total=total, desc="Reading chunks for BM25") as bar:
            while offset < total:
                got = collection.get(limit=page, offset=offset, include=["documents"])
                batch_ids = got.get("ids") or []
                if not batch_ids:
                    break
                ids.extend(batch_ids)
                texts.extend(got.get("documents") or [""] * len(batch_ids))
                offset += len(batch_ids)
                bar.update(len(batch_ids))

        print(f"[bm25] tokenising {len(texts)} chunks ...")
        tokens = bm25s.tokenize(texts, stopwords="en", show_progress=True)
        retriever = bm25s.BM25()
        retriever.index(tokens, show_progress=True)
        return cls(retriever, ids)

    def save(self, directory=None) -> Path:
        directory = Path(directory or PATHS.bm25)
        directory.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(directory), corpus=None)
        (directory / "ids.json").write_text(json.dumps(self.ids))
        return directory

    @classmethod
    def load(cls, directory=None) -> Optional["BM25Index"]:
        """Returns None when no index has been built yet."""
        directory = Path(directory or PATHS.bm25)
        ids_file = directory / "ids.json"
        if not ids_file.exists():
            return None
        try:
            import bm25s

            retriever = bm25s.BM25.load(str(directory), load_corpus=False)
        except Exception as exc:
            print(f"[bm25] could not load index at {directory}: {exc}")
            return None
        return cls(retriever, json.loads(ids_file.read_text()))

    # ---------------------------------------------------------------- query

    def search(self, query: str, k: int = 30) -> List[Tuple[str, float]]:
        import bm25s

        if not query.strip() or not self.ids:
            return []
        k = min(k, len(self.ids))
        tokens = bm25s.tokenize(query, stopwords="en", show_progress=False)
        indices, scores = self.retriever.retrieve(tokens, k=k, show_progress=False)
        return [(self.ids[int(idx)], float(score)) for idx, score in zip(indices[0], scores[0])]
