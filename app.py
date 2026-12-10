import os
import sys
import logging
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.pipeline import build_rag_pipeline
from rag.retriever import retrieve_documents
from rag.answer_generator import generate_answer


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Question cannot be empty")
        return value


# Return validation errors in the format required by the assignment.
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    errors = exc.errors()
    first_error = errors[0] if errors else {}

    error_type = first_error.get("type", "")
    location = first_error.get("loc", ())

    if "question" in location and error_type == "missing":
        message = "Question is required"
    elif error_type == "string_too_short":
        message = "Question cannot be empty"
    elif error_type == "string_too_long":
        message = "Question must not exceed 1000 characters"
    elif "question" in location and error_type == "value_error":
        message = "Question cannot be empty"
    else:
        message = "Invalid request"

    return JSONResponse(
        status_code=422,
        content={"error": message}
    )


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

    except Exception:
        logger.exception("An error occurred while processing the question.")
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error"}
        )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)