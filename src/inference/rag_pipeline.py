# src/inference/rag_pipeline.py  (drop-in replacement)
from .prompt_templates import RAG_PROMPT
from src.retrieval.retriever import MultimodalRetriever
from src.serving.vllm_client import VLLMClient
import textwrap
import re
from typing import Tuple

MAX_CHARS_PER_DOC = 600  # truncate each doc to ~600 chars
MAX_TOTAL_DOCS = 6       # limit how many docs we include combined

def _first_row_or_empty(results: dict):
    # chroma returns lists per query. We expect single-query inputs, so take index 0 safely.
    if not results:
        return []
    docs = results.get("documents", [])
    if isinstance(docs, list) and len(docs) > 0:
        return docs[0] or []
    return []

def _truncate(s: str, n=MAX_CHARS_PER_DOC):
    if not s:
        return ""
    s = " ".join(s.split())
    if len(s) <= n:
        return s
    return s[:n] + " ...[truncated]"

class RAGPipeline:
    def __init__(self, vllm_base_url="http://localhost:8000/v1", top_k=5):
        self.retriever = MultimodalRetriever(top_k=top_k)
        self.llm = VLLMClient(base_url=vllm_base_url)

    def build_context(self, text_results, image_results) -> Tuple[str, str, list, list]:
        # Return: (text_ctx_str, image_ctx_str, text_ids, image_ids)
        text_docs = _first_row_or_empty(text_results)
        image_docs = _first_row_or_empty(image_results)

        # optionally limit docs
        text_docs = text_docs[:MAX_TOTAL_DOCS]
        image_docs = image_docs[:MAX_TOTAL_DOCS]

        def fmt_docs(docs):
            out = []
            ids = []
            for idx, d in enumerate(docs):
                # d may be a string (document) or metadata dict — your code stored documents already
                if isinstance(d, str):
                    doc_text = d
                    doc_id = f"text_{idx}"
                elif isinstance(d, dict):
                    # If chroma was saved with metadata docs as dicts, try metadata
                    doc_id = d.get("id") or d.get("metadata", {}).get("id") or f"text_{idx}"
                    doc_text = d.get("metadata", {}).get("text") or d.get("document") or str(d)
                else:
                    # fallback
                    doc_id = getattr(d, "id", f"text_{idx}")
                    doc_text = str(d)
                doc_text = _truncate(doc_text)
                out.append(f"[{doc_id}] {doc_text}")
                ids.append(doc_id)
            return "\n\n".join(out), ids

        text_block, text_ids = fmt_docs(text_docs)
        img_block, img_ids = fmt_docs(image_docs)
        return text_block, img_block, text_ids, img_ids

    def _verify_citations(self, answer: str, available_ids: list) -> dict:
        # finds bracketed citations and checks if they exist in available_ids
        cited = re.findall(r"\[([^\]]+)\]", answer)
        missing = [c for c in cited if c not in set(available_ids)]
        return {"cited": cited, "missing_cited": missing}

    def answer(self, question: str):
        t_res, i_res = self.retriever.retrieve(question)
        text_ctx, img_ctx, text_ids, img_ids = self.build_context(t_res, i_res)

        # Compose prompt using template but with safety truncation applied earlier
        prompt = RAG_PROMPT.format(
            text_context=text_ctx or "No relevant text found.",
            image_context=img_ctx or "No relevant image-derived text found.",
            question=question,
        )

        # Call the LLM — your VLLMClient.chat(prompt) returns text content
        # Use a low temperature by default for factual answers (vllm_client has default 0.2)
        try:
            answer = self.llm.chat(prompt)
        except Exception as e:
            error_msg = str(e)
            if "Connection refused" in error_msg or "Failed to establish a new connection" in error_msg:
                raise RuntimeError(
                    f"Cannot connect to vLLM server at {self.llm.base_url}. "
                    "Please ensure the vLLM server is running. "
                    "You can start it with: bash scripts/launch_vllm.sh"
                ) from e
            else:
                raise

        # Post-check: ensure citations in answer exist among retrieved ids
        all_ids = text_ids + img_ids
        verification = self._verify_citations(answer, all_ids)

        return {
            "question": question,
            "prompt": prompt,
            "answer": answer,
            "retrieved_text_ids": text_ids,
            "retrieved_image_ids": img_ids,
            "citation_check": verification,
        }


# from .prompt_templates import RAG_PROMPT
# from src.retrieval.retriever import MultimodalRetriever
# from src.serving.vllm_client import VLLMClient

# class RAGPipeline:
#     def __init__(self, vllm_base_url="http://localhost:8000/v1"):
#         self.retriever = MultimodalRetriever()
#         self.llm = VLLMClient(base_url=vllm_base_url)

#     def build_context(self, text_results, image_results):
#         def join_docs(results):
#             docs = results["documents"][0] if results["documents"] else []
#             return "\n\n".join(docs)

#         text_ctx = join_docs(text_results)
#         img_ctx = join_docs(image_results)
#         return text_ctx, img_ctx

#     def answer(self, question: str):
#         t_res, i_res = self.retriever.retrieve(question)
#         text_ctx, img_ctx = self.build_context(t_res, i_res)

#         prompt = RAG_PROMPT.format(
#             text_context=text_ctx,
#             image_context=img_ctx,
#             question=question,
#         )
#         answer = self.llm.chat(prompt)
#         return answer
