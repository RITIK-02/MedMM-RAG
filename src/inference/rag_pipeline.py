"""End-to-end RAG: retrieve -> build a cited context -> generate.

Context entries carry real, stable source tags (``[S1]`` ... ``[Sn]``) that map
back to Chroma ids. The earlier version relabelled everything ``text_0..text_4``
in *both* blocks, so two different documents shared a tag and the citation check
could never fail.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from src.config import PROMPTING, RETRIEVAL, SERVING
from src.inference.prompt_templates import IMAGE_QUERY_PROMPT, RAG_PROMPT, SYSTEM_PROMPT
from src.retrieval.retriever import MultimodalRetriever, RetrievedItem
from src.serving.vllm_client import VLLMClient

ImageInput = Union[str, Image.Image]


def _truncate(text: str, limit: int = PROMPTING.max_chars_per_doc) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + " ...[truncated]"


@dataclass
class Source:
    tag: str
    chunk_id: str
    doc_id: str
    origin: str
    modality: str
    score: float
    text: str
    path: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RAGPipeline:
    def __init__(
        self,
        vllm_base_url: str = SERVING.vllm_base_url,
        top_k: int = RETRIEVAL.top_k,
        retriever: Optional[MultimodalRetriever] = None,
        llm: Optional[VLLMClient] = None,
    ):
        self.retriever = retriever or MultimodalRetriever(top_k=top_k)
        self.llm = llm or VLLMClient(base_url=vllm_base_url)

    # ------------------------------------------------------------- context

    @staticmethod
    def _render(sources: List[Source]) -> str:
        return "\n\n".join(f"[{s.tag}] ({s.origin}) {s.text}" for s in sources)

    def build_context(self, text_items: List[RetrievedItem], image_items: List[RetrievedItem]):
        """Assign one tag per retrieved item and render both context blocks."""
        text_items = text_items[: PROMPTING.max_text_snippets]
        image_items = image_items[: PROMPTING.max_image_snippets]

        sources: List[Source] = []
        for index, item in enumerate(text_items + image_items, start=1):
            meta = item.metadata or {}
            origin = str(meta.get("source") or ("imaging case" if item.modality == "image" else "corpus"))
            sources.append(
                Source(
                    tag=f"S{index}",
                    chunk_id=item.id,
                    doc_id=item.doc_id,
                    origin=origin,
                    modality=item.modality,
                    score=round(float(item.score), 5),
                    text=_truncate(item.text),
                    path=meta.get("path"),
                )
            )

        n_text = len(text_items)
        text_block = self._render(sources[:n_text]) or "No relevant text retrieved."
        image_block = self._render(sources[n_text:]) or "No similar imaging cases retrieved."
        return text_block, image_block, sources

    @staticmethod
    def verify_citations(answer: str, sources: List[Source]) -> Dict[str, Any]:
        valid = {s.tag for s in sources}
        # Models group citations - "[S1, S2, S6]" or "[S3; S4]" - so match tags
        # inside a bracket rather than requiring one tag per bracket. Matching
        # only "[S1]" under-counts and reports genuinely cited sources as
        # uncited.
        cited = [
            tag
            for group in re.findall(r"\[([^\]]+)\]", answer)
            for tag in re.findall(r"\bS\d+\b", group)
        ]
        unique = list(dict.fromkeys(cited))
        return {
            "cited": unique,
            "invalid": [tag for tag in unique if tag not in valid],
            "uncited_sources": sorted(valid - set(unique), key=lambda t: int(t[1:])),
            "grounded": bool(unique) and all(tag in valid for tag in unique),
        }

    # -------------------------------------------------------------- answer

    def answer(
        self,
        question: Optional[str] = None,
        image: Optional[ImageInput] = None,
        top_k: Optional[int] = None,
        send_image_to_vlm: bool = SERVING.send_image_to_vlm,
    ) -> Dict[str, Any]:
        result = self.retriever.retrieve(question=question, image=image, top_k=top_k)
        text_block, image_block, sources = self.build_context(result.text_items, result.image_items)

        if image is not None:
            clause = f' with the question: "{question}"' if question else ""
            prompt = IMAGE_QUERY_PROMPT.format(
                question_clause=clause, text_context=text_block, image_context=image_block
            )
        else:
            prompt = RAG_PROMPT.format(
                text_context=text_block, image_context=image_block, question=question
            )

        images = [image] if (image is not None and send_image_to_vlm) else None
        answer = self.llm.chat(prompt, images=images, system=SYSTEM_PROMPT)

        return {
            "question": question,
            "has_image": image is not None,
            "answer": answer,
            "sources": [s.as_dict() for s in sources],
            "bridge_queries": result.bridge_queries,
            "citation_check": self.verify_citations(answer, sources),
            "prompt": prompt,
        }
