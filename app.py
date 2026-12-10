
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.pipeline import build_rag_pipeline
from rag.retriever import retrieve_documents
from rag.answer_generator import generate_answer


app = FastAPI(
    title="Company Policy Q&A Assistant",
    description="An assistant that answers employee questions using company policies.",
    version="1.0.0"
)

# Build the RAG pipeline when the application starts.
pipeline = build_rag_pipeline()

model = pipeline["model"]
vector_store = pipeline["vector_store"]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/ask")
def ask_question(request: AskRequest):
    question = request.question

    try:
        retrieved_documents = retrieve_documents(
            question=question,
            model=model,
            vector_store=vector_store,
            top_k=3,
            similarity_threshold=0.35
        )

        result = generate_answer(
            question=question,
            retrieved_documents=retrieved_documents
        )

        return result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
