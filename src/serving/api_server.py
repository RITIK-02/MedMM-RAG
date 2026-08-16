"""FastAPI front end.

    uvicorn src.serving.api_server:app --host 0.0.0.0 --port 8080

Endpoints:
    GET  /health     - index and generator status
    POST /qa         - {"question": "...", "top_k": 5}
    POST /qa/image   - multipart upload: file=<x-ray>, question=<optional text>
"""
from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from src.config import RETRIEVAL
from src.inference.rag_pipeline import RAGPipeline
from src.serving.vllm_client import VLLMError

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading the encoders takes ~20s; do it once at startup rather than on the
    # first request (and not at import time, which broke `--reload` and tests).
    STATE["rag"] = RAGPipeline()
    yield
    STATE.clear()


app = FastAPI(title="med-mm-rag", version="1.0", lifespan=lifespan)


class Query(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=50)


def _pipeline() -> RAGPipeline:
    rag = STATE.get("rag")
    if rag is None:
        raise HTTPException(status_code=503, detail="pipeline still starting")
    return rag


@app.get("/health")
def health():
    rag = STATE.get("rag")
    if rag is None:
        return {"status": "starting"}
    return {
        "status": "ok",
        "text_chunks": rag.retriever.text_collection.count(),
        "images": rag.retriever.image_collection.count(),
        "bm25": rag.retriever.bm25 is not None,
        "generator": rag.llm.model,
        "generator_reachable": rag.llm.is_available(),
        "top_k": rag.retriever.top_k,
    }


@app.post("/qa")
def qa_endpoint(query: Query):
    try:
        return _pipeline().answer(question=query.question, top_k=query.top_k)
    except VLLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/qa/image")
async def qa_image_endpoint(
    file: UploadFile = File(...),
    question: Optional[str] = Form(default=None),
    top_k: int = Form(default=RETRIEVAL.top_k),
):
    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"could not read image: {exc}") from exc
    try:
        return _pipeline().answer(question=question, image=image, top_k=top_k)
    except VLLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
