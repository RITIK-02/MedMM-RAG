from fastapi import FastAPI
from pydantic import BaseModel
from src.inference.rag_pipeline import RAGPipeline

app = FastAPI()
rag = RAGPipeline()

class Query(BaseModel):
    question: str

@app.post("/qa")
def qa_endpoint(q: Query):
    answer = rag.answer(q.question)
    return {"answer": answer}
