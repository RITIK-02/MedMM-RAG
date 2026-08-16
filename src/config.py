"""Central configuration for med-mm-rag.

Every path and model name used by the pipeline lives here so that scripts,
retriever and server cannot drift apart. Anything can be overridden with an
environment variable of the same name, e.g.

    MEDRAG_TOP_K=8 python scripts/run_rag_demo.py --question "..."
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default):
    raw = os.environ.get(f"MEDRAG_{name}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, Path):
        return Path(raw)
    return raw


@dataclass
class Paths:
    root: Path = ROOT
    raw: Path = field(default_factory=lambda: ROOT / "data" / "raw")
    processed: Path = field(default_factory=lambda: ROOT / "data" / "processed")

    # Prepared corpora
    text_corpus: Path = field(
        default_factory=lambda: _env("TEXT_CORPUS", ROOT / "data" / "processed" / "text_corpus.jsonl")
    )
    image_meta: Path = field(
        default_factory=lambda: _env("IMAGE_META", ROOT / "data" / "raw" / "iu_xray_images_meta.jsonl")
    )

    # Vector store. Note this is a *new* directory: the legacy index under
    # data/processed/chroma was built with unusable image vectors (randomly
    # initialised MedCLIP) and uuid4 document ids, and is kept only for reference.
    chroma: Path = field(default_factory=lambda: _env("CHROMA_DIR", ROOT / "data" / "processed" / "chroma_v2"))
    bm25: Path = field(default_factory=lambda: _env("BM25_DIR", ROOT / "data" / "processed" / "bm25"))
    results: Path = field(default_factory=lambda: ROOT / "results")


@dataclass
class Models:
    # Dense text retrieval over the document corpus (768-d).
    # Chosen by scripts/compare_text_encoders.py: on 5,000 PubMedQA
    # question->abstract pairs this scores recall@10 = 1.00 against
    # PubMedBERT's 0.42. Plain PubMedBERT was never contrastively trained, so
    # its mean-pooled vectors are not a retrieval space - it was the single
    # biggest weakness in the original pipeline.
    text_encoder: str = _env("TEXT_ENCODER", "abhinand/MedEmbed-base-v0.1")
    # Shared image/text space for cross-modal retrieval (512-d).
    # BiomedCLIP is loaded through open_clip; it replaces MedCLIP, whose
    # pretrained weights ship separately and whose projection heads are random
    # unless explicitly loaded.
    clip_encoder: str = _env("CLIP_ENCODER", "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    # Optional local weights to load over the BiomedCLIP backbone, produced by
    # src/finetune/train_biomedclip.py. Empty means plain zero-shot BiomedCLIP.
    # Changing this requires rebuilding the image collection.
    clip_checkpoint: str = _env("CLIP_CHECKPOINT", "")
    # Generator served over an OpenAI-compatible endpoint (vLLM).
    generator: str = _env("GENERATOR", "google/gemma-3-4b-it")


@dataclass
class Collections:
    text: str = _env("TEXT_COLLECTION", "med_text")
    images: str = _env("IMAGE_COLLECTION", "med_images")


@dataclass
class Retrieval:
    top_k: int = _env("TOP_K", 5)
    # Candidates pulled from each retriever before fusion/reranking.
    candidate_k: int = _env("CANDIDATE_K", 30)
    hybrid: bool = _env("HYBRID", True)          # fuse dense + BM25 with RRF
    rrf_k: int = _env("RRF_K", 60)               # reciprocal-rank-fusion constant
    # Relative trust in each retriever during fusion. Equal weights make the
    # fused ranking worse than its best component whenever one retriever is
    # weak: with the old encoder, hybrid recall@1 was 0.13 while BM25 alone
    # reached 0.85. Verify with `eval_retrieval.py --benchmark text --compare`
    # after changing an encoder.
    dense_weight: float = _env("DENSE_WEIGHT", 1.0)
    sparse_weight: float = _env("SPARSE_WEIGHT", 1.0)
    # Cross-encoder reranking of the fused candidates, one forward pass each.
    # On by default because it was measured, not assumed: it lifts the
    # realistic findings_text benchmark from precision@10 0.297 to 0.380, and
    # still adds recall@1 0.913 -> 0.947 on the near-saturated text benchmark.
    # Set MEDRAG_RERANK=false to trade that accuracy back for latency.
    rerank: bool = _env("RERANK", True)
    reranker_model: str = _env("RERANKER_MODEL", "ncbi/MedCPT-Cross-Encoder")
    rerank_candidates: int = _env("RERANK_CANDIDATES", 30)
    # When a query is an image, bridge into the text corpus by re-querying with
    # the reports of the nearest images.
    image_bridge_reports: int = _env("IMAGE_BRIDGE_REPORTS", 2)
    # Weight of a secondary query (a bridge report, or the 2nd..nth report)
    # relative to the primary one during fusion. Without this, a document that
    # is merely present in every ranking outranks the best hit for the actual
    # question.
    secondary_query_weight: float = _env("SECONDARY_QUERY_WEIGHT", 0.4)


@dataclass
class Indexing:
    chunk_tokens: int = _env("CHUNK_TOKENS", 384)
    chunk_overlap: int = _env("CHUNK_OVERLAP", 64)
    text_batch_size: int = _env("TEXT_BATCH_SIZE", 64)
    image_batch_size: int = _env("IMAGE_BATCH_SIZE", 32)
    chroma_batch_size: int = _env("CHROMA_BATCH_SIZE", 4000)
    max_length: int = _env("MAX_LENGTH", 512)
    # Sources kept when building the corpus. MedMCQA is excluded by default:
    # multiple-choice exam items dominated the old index by volume and gave the
    # generator trivia instead of clinical prose to ground on.
    sources: tuple = tuple(
        _env("SOURCES", "iu_xray_reports,pubmed_abstracts,pubmedqa").split(",")
    )


def _discover_vllm_url() -> str:
    """Env var, else the endpoint the Slurm serve job published, else localhost.

    slurm/serve_vllm.sbatch binds a free port (shared nodes: port 8000 is often
    someone else's server) and writes the resulting URL here.
    """
    from_env = os.environ.get("MEDRAG_VLLM_BASE_URL")
    if from_env:
        return from_env
    published = ROOT / "results" / "vllm_endpoint.txt"
    if published.exists():
        url = published.read_text().strip()
        if url:
            return url
    return "http://localhost:8000/v1"


@dataclass
class Serving:
    vllm_base_url: str = field(default_factory=_discover_vllm_url)
    api_key: str = _env("VLLM_API_KEY", "EMPTY")
    request_timeout: int = _env("REQUEST_TIMEOUT", 180)
    max_tokens: int = _env("MAX_TOKENS", 640)
    temperature: float = _env("TEMPERATURE", 0.2)
    # Pass the query image itself to the generator (gemma-3 is a VLM).
    send_image_to_vlm: bool = _env("SEND_IMAGE_TO_VLM", True)


@dataclass
class Prompting:
    max_chars_per_doc: int = _env("MAX_CHARS_PER_DOC", 900)
    max_text_snippets: int = _env("MAX_TEXT_SNIPPETS", 6)
    max_image_snippets: int = _env("MAX_IMAGE_SNIPPETS", 4)


PATHS = Paths()
MODELS = Models()
COLLECTIONS = Collections()
RETRIEVAL = Retrieval()
INDEXING = Indexing()
SERVING = Serving()
PROMPTING = Prompting()


def device() -> str:
    forced = os.environ.get("MEDRAG_DEVICE")
    if forced:
        return forced
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
