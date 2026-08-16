"""Builds the Chroma collections.

Differences from the first version, all of which were bugs in practice:

  * document ids come from the corpus (``doc_id::c<i>``) instead of
    ``uuid.uuid4()``, so a retrieved snippet can be traced back to its source
    and re-running the build upserts rather than duplicating the corpus;
  * collections are created with ``hnsw:space=cosine`` and vectors are
    normalised, matching how both encoders were trained (the old index used
    Chroma's default L2 space);
  * documents are chunked instead of truncated at 512 tokens;
  * embedding and insertion are streamed in blocks, so a 200k-document corpus
    does not have to be held in memory as Python lists.
"""
from __future__ import annotations

from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import chromadb
import numpy as np
from tqdm.auto import tqdm

from src.config import COLLECTIONS, INDEXING, PATHS
from src.data.chunking import Chunker
from src.embeddings.image_embedder import ImageEmbedder, _as_pil
from src.embeddings.text_embedder import TextEmbedder

COSINE = {"hnsw:space": "cosine"}


def sanitize_meta(meta: Optional[dict]) -> dict:
    """Chroma only accepts str/int/float/bool metadata values."""
    clean: Dict[str, object] = {}
    for key, value in (meta or {}).items():
        if value is None:
            continue
        if isinstance(value, bool) or isinstance(value, (int, float, str)):
            clean[str(key)] = value
        elif isinstance(value, (list, tuple, set)):
            joined = "; ".join(str(v) for v in value if v is not None)
            if joined:
                clean[str(key)] = joined
        else:
            clean[str(key)] = str(value)
    return clean


def _blocks(iterable: Iterable, size: int) -> Iterator[list]:
    block = []
    for item in iterable:
        block.append(item)
        if len(block) >= size:
            yield block
            block = []
    if block:
        yield block


class IndexBuilder:
    def __init__(
        self,
        persist_dir=None,
        text_embedder: Optional[TextEmbedder] = None,
        image_embedder: Optional[ImageEmbedder] = None,
        lazy: bool = True,
    ):
        self.persist_dir = str(persist_dir or PATHS.chroma)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self._text_embedder = text_embedder
        self._image_embedder = image_embedder
        if not lazy:
            _ = self.text_embedder, self.image_embedder

    # Encoders are loaded on first use so that a text-only build never pays for
    # the vision tower (and vice versa).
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

    def _collection(self, name: str):
        return self.client.get_or_create_collection(name, metadata=COSINE)

    def reset(self, name: str) -> None:
        try:
            self.client.delete_collection(name)
            print(f"[index] dropped existing collection '{name}'")
        except Exception:
            pass

    def existing_ids(self, name: str) -> set:
        try:
            col = self.client.get_collection(name)
        except Exception:
            return set()
        found = set()
        offset, page = 0, 20000
        total = col.count()
        with tqdm(total=total, desc=f"scanning '{name}'", leave=False) as bar:
            while offset < total:
                got = col.get(limit=page, offset=offset, include=[])
                ids = got.get("ids") or []
                if not ids:
                    break
                found.update(ids)
                offset += len(ids)
                bar.update(len(ids))
        return found

    # ------------------------------------------------------------------ text

    def add_text_docs(
        self,
        docs: Iterable[dict],
        chunk: bool = True,
        batch_size: int = INDEXING.text_batch_size,
        block_size: int = INDEXING.chroma_batch_size,
        skip_ids: Optional[set] = None,
        total: Optional[int] = None,
    ) -> int:
        """Index ``{"id", "text", "meta"}`` records into the text collection."""
        collection = self._collection(COLLECTIONS.text)
        chunker = (
            Chunker(self.text_embedder.tokenizer, INDEXING.chunk_tokens, INDEXING.chunk_overlap)
            if chunk
            else None
        )
        skip_ids = skip_ids or set()

        def records() -> Iterator[dict]:
            for doc in docs:
                doc_id = str(doc["id"])
                meta = dict(doc.get("meta") or {})
                for field in ("source", "origin_id"):
                    if doc.get(field) is not None:
                        meta.setdefault(field, doc[field])
                if chunker is None:
                    yield {"id": doc_id, "text": doc["text"], "meta": {**meta, "doc_id": doc_id}}
                else:
                    yield from chunker.chunk_document(doc_id, doc["text"], meta)

        written = 0
        bar = tqdm(total=total, desc="Indexing text", unit="doc")
        for block in _blocks(records(), block_size):
            bar.update(len({r["meta"]["doc_id"] for r in block}))
            block = [r for r in block if r["id"] not in skip_ids and r["text"].strip()]
            if not block:
                continue
            # Guard against duplicate ids inside a block (Chroma rejects them).
            seen, deduped = set(), []
            for rec in block:
                if rec["id"] in seen:
                    continue
                seen.add(rec["id"])
                deduped.append(rec)

            texts = [r["text"] for r in deduped]
            embeddings = self.text_embedder.embed(
                texts, batch_size=batch_size, max_length=INDEXING.max_length, show_progress=True
            )
            collection.upsert(
                ids=[r["id"] for r in deduped],
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=[sanitize_meta(r["meta"]) for r in deduped],
            )
            written += len(deduped)
            bar.set_postfix(chunks=written)
        bar.close()
        print(f"[index] {written} text chunks in '{COLLECTIONS.text}' (total {collection.count()})")
        return written

    # ----------------------------------------------------------------- image

    def add_image_docs(
        self,
        image_items: Iterable[dict],
        batch_size: int = INDEXING.image_batch_size,
        block_size: int = 512,
        skip_ids: Optional[set] = None,
        total: Optional[int] = None,
    ) -> int:
        """Index ``{"id", "image"|"path", "caption", "meta"}`` records.

        The vector is the BiomedCLIP *image* embedding; the stored document is
        the radiology report, which is what the generator eventually reads.
        """
        collection = self._collection(COLLECTIONS.images)
        skip_ids = skip_ids or set()
        written = 0

        bar = tqdm(total=total, desc="Indexing images", unit="img")
        for block in _blocks(image_items, block_size):
            bar.update(len(block))
            block = [b for b in block if str(b["id"]) not in skip_ids]
            if not block:
                continue

            # Decode here rather than inside the embedder so that one corrupt
            # file cannot abort a whole block.
            keep, loaded = [], []
            for item in block:
                try:
                    source = item.get("image") if item.get("image") is not None else item["path"]
                    loaded.append(_as_pil(source))
                    keep.append(item)
                except Exception as exc:
                    print(f"[index] skipping image {item['id']}: {exc}")
            if not keep:
                continue

            embeddings = self.image_embedder.embed_images(loaded, batch_size=batch_size)
            metas = []
            for item in keep:
                meta = dict(item.get("meta") or {})
                if item.get("path"):
                    meta.setdefault("path", str(item["path"]))
                metas.append(sanitize_meta(meta))

            collection.upsert(
                ids=[str(item["id"]) for item in keep],
                embeddings=embeddings.tolist(),
                documents=[item.get("caption") or "" for item in keep],
                metadatas=metas,
            )
            written += len(keep)
            bar.set_postfix(indexed=written)
        bar.close()
        print(f"[index] {written} images in '{COLLECTIONS.images}' (total {collection.count()})")
        return written
