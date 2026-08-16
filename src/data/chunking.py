"""Sentence-aware chunking measured in encoder tokens.

The previous pipeline embedded whole documents with ``max_length=512``, so
everything past the first ~512 tokens of a document was silently dropped - for
a corpus whose median document is ~1.4k characters that discarded a large part
of the text. Chunks here are built from whole sentences so the stored document
text stays verbatim (important: the encoder tokenizer is uncased, so decoding
token ids back to text would destroy casing and punctuation).
"""
from __future__ import annotations

import re
from typing import Iterator, List, Optional, Sequence

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n{2,}")


def split_sentences(text: str) -> List[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


class Chunker:
    """Splits documents into overlapping chunks of at most ``chunk_tokens``."""

    def __init__(self, tokenizer, chunk_tokens: int = 384, overlap_tokens: int = 64):
        self.tokenizer = tokenizer
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = min(overlap_tokens, max(chunk_tokens - 1, 0))

    def _token_counts(self, sentences: Sequence[str]) -> List[int]:
        if not sentences:
            return []
        enc = self.tokenizer(
            list(sentences),
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        return [len(ids) for ids in enc["input_ids"]]

    def _hard_split(self, sentence: str, n_tokens: int) -> List[str]:
        """Fallback for a single sentence longer than the chunk budget."""
        words = sentence.split()
        if len(words) <= 1:
            return [sentence]
        n_parts = max(2, -(-n_tokens // self.chunk_tokens))
        size = -(-len(words) // n_parts)
        return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]

    def chunk(self, text: str) -> List[str]:
        text = " ".join((text or "").split())
        if not text:
            return []

        sentences = split_sentences(text)
        counts = self._token_counts(sentences)

        # Break oversized sentences down before packing.
        flat_sents: List[str] = []
        flat_counts: List[int] = []
        for sent, count in zip(sentences, counts):
            if count <= self.chunk_tokens:
                flat_sents.append(sent)
                flat_counts.append(count)
                continue
            pieces = self._hard_split(sent, count)
            flat_sents.extend(pieces)
            flat_counts.extend(self._token_counts(pieces))

        chunks: List[str] = []
        cur: List[str] = []
        cur_counts: List[int] = []
        cur_total = 0

        for sent, count in zip(flat_sents, flat_counts):
            if cur and cur_total + count > self.chunk_tokens:
                chunks.append(" ".join(cur))
                # Carry the tail of the current chunk into the next one.
                keep: List[str] = []
                keep_counts: List[int] = []
                kept = 0
                for s, c in zip(reversed(cur), reversed(cur_counts)):
                    if kept + c > self.overlap_tokens:
                        break
                    keep.insert(0, s)
                    keep_counts.insert(0, c)
                    kept += c
                cur, cur_counts, cur_total = keep, keep_counts, kept
            cur.append(sent)
            cur_counts.append(count)
            cur_total += count

        if cur:
            chunks.append(" ".join(cur))
        return chunks

    def chunk_document(self, doc_id: str, text: str, meta: Optional[dict] = None) -> Iterator[dict]:
        """Yield ``{"id", "text", "meta"}`` records with stable, traceable ids."""
        pieces = self.chunk(text)
        total = len(pieces)
        for i, piece in enumerate(pieces):
            chunk_meta = dict(meta or {})
            chunk_meta.update({"doc_id": doc_id, "chunk_index": i, "n_chunks": total})
            yield {"id": f"{doc_id}::c{i}", "text": piece, "meta": chunk_meta}
