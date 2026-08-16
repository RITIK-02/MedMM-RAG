#!/usr/bin/env python3
"""Unit tests for the pure logic - no models, no index, no network.

    python tests/test_units.py        (or: pytest tests/test_units.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.chunking import Chunker, split_sentences  # noqa: E402
from src.embeddings.index_builder import sanitize_meta  # noqa: E402
from src.inference.rag_pipeline import RAGPipeline, Source, _truncate  # noqa: E402
from src.retrieval.retriever import RetrievedItem, _rrf  # noqa: E402


class WordTokenizer:
    """Stand-in for a HF fast tokenizer: one token per word."""

    def __call__(self, texts, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        return {"input_ids": [text.split() for text in texts]}


def test_split_sentences():
    assert split_sentences("A one. B two! C three?") == ["A one.", "B two!", "C three?"]
    assert split_sentences("") == []


def test_chunker_respects_budget_and_overlaps():
    chunker = Chunker(WordTokenizer(), chunk_tokens=10, overlap_tokens=4)
    text = " ".join(f"Sentence number {i} here." for i in range(12))
    chunks = chunker.chunk(text)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 10 for c in chunks), [len(c.split()) for c in chunks]
    # consecutive chunks share at least one sentence
    assert chunks[0].split()[-4:] == chunks[1].split()[:4]


def test_chunker_splits_oversized_sentence():
    chunker = Chunker(WordTokenizer(), chunk_tokens=5, overlap_tokens=1)
    chunks = chunker.chunk("word " * 40)
    assert chunks and all(len(c.split()) <= 5 for c in chunks)


def test_chunk_ids_are_stable_and_traceable():
    chunker = Chunker(WordTokenizer(), chunk_tokens=6, overlap_tokens=2)
    text = " ".join(f"Line {i} of text." for i in range(6))
    first = list(chunker.chunk_document("pubmedqa_42", text, {"source": "pubmedqa"}))
    second = list(chunker.chunk_document("pubmedqa_42", text, {"source": "pubmedqa"}))
    assert [c["id"] for c in first] == [c["id"] for c in second]
    assert first[0]["id"] == "pubmedqa_42::c0"
    assert all(c["meta"]["doc_id"] == "pubmedqa_42" for c in first)
    assert first[0]["meta"]["n_chunks"] == len(first)


def test_sanitize_meta_drops_none_and_flattens():
    clean = sanitize_meta({"a": None, "b": 3, "c": "x", "d": ["p", None, "q"], "e": {"k": 1}, "f": True})
    assert "a" not in clean                      # Chroma rejects None values
    assert clean["b"] == 3 and clean["c"] == "x" and clean["f"] is True
    assert clean["d"] == "p; q"
    assert isinstance(clean["e"], str)


def test_rrf_weights_favour_the_primary_query():
    primary = ["doc_a", "doc_b"]
    secondary = ["doc_b", "doc_a"]
    even = _rrf([primary, secondary])
    assert abs(even["doc_a"] - even["doc_b"]) < 1e-12   # symmetric without weights
    weighted = _rrf([primary, secondary], weights=[1.0, 0.4])
    assert weighted["doc_a"] > weighted["doc_b"]


def test_verify_citations():
    sources = [
        Source("S1", "d1::c0", "d1", "pubmedqa", "text", 0.5, "text one"),
        Source("S2", "d2::c0", "d2", "corpus", "text", 0.4, "text two"),
    ]
    ok = RAGPipeline.verify_citations("Cardiomegaly is present [S1]. Effusion too [S2].", sources)
    assert ok["cited"] == ["S1", "S2"] and ok["invalid"] == [] and ok["grounded"]

    bad = RAGPipeline.verify_citations("Something invented [S7].", sources)
    assert bad["invalid"] == ["S7"] and not bad["grounded"]

    none = RAGPipeline.verify_citations("No citations at all.", sources)
    assert not none["grounded"] and none["uncited_sources"] == ["S1", "S2"]


def test_verify_citations_handles_grouped_tags():
    sources = [
        Source(f"S{i}", f"d{i}::c0", f"d{i}", "corpus", "text", 0.5, f"text {i}") for i in range(1, 4)
    ]
    # Models write "[S1, S2]" and "[S2; S3]", not one tag per bracket.
    checked = RAGPipeline.verify_citations("Enlarged heart [S1, S2]. Clear lungs [S2; S3].", sources)
    assert checked["cited"] == ["S1", "S2", "S3"]
    assert checked["uncited_sources"] == [] and checked["grounded"]

    mixed = RAGPipeline.verify_citations("Claim [S1, S9].", sources)
    assert mixed["invalid"] == ["S9"] and not mixed["grounded"]


def test_build_context_tags_are_unique_across_blocks():
    text_items = [RetrievedItem(id=f"t{i}::c0", text=f"text {i}", score=0.9 - i / 10,
                                metadata={"doc_id": f"t{i}", "source": "pubmedqa"}) for i in range(3)]
    image_items = [RetrievedItem(id=f"img{i}", text=f"report {i}", score=0.8,
                                 metadata={"path": f"/x/{i}.png"}, modality="image") for i in range(2)]
    pipeline = RAGPipeline.__new__(RAGPipeline)   # no encoders needed for this
    text_block, image_block, sources = pipeline.build_context(text_items, image_items)

    tags = [s.tag for s in sources]
    assert tags == ["S1", "S2", "S3", "S4", "S5"], tags
    assert len(set(tags)) == len(tags)            # the old code reused text_0 in both blocks
    assert "[S1]" in text_block and "[S4]" in image_block
    assert "[S4]" not in text_block
    assert sources[3].modality == "image" and sources[3].path == "/x/0.png"


def test_truncate():
    assert _truncate("a  b\n c") == "a b c"
    assert _truncate("x" * 50, 10).startswith("x" * 10) and "truncated" in _truncate("x" * 50, 10)


def test_metrics():
    from scripts.eval_retrieval import score
    from scripts.eval_generation import parse_verdict, rouge_l, token_f1

    perfect = score(["a", "b", "c"], {"a"})
    assert perfect["recall@1"] == 1.0 and perfect["mrr"] == 1.0
    third = score(["x", "y", "a"], {"a"})
    assert third["recall@1"] == 0.0 and third["recall@5"] == 1.0 and abs(third["mrr"] - 1 / 3) < 1e-9
    assert score(["x"], {"a"})["ndcg"] == 0.0

    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert token_f1("nothing", "else here") == 0.0
    assert rouge_l("a b c d", "a b c d") == 1.0
    assert 0 < rouge_l("a x c", "a b c") < 1

    assert parse_verdict("VERDICT: YES\n\nBecause ...") == "yes"
    assert parse_verdict("Maybe, the evidence is mixed") == "maybe"
    assert parse_verdict("The abstract reports ...") is None


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
