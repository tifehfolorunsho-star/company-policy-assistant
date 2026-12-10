
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

EMBEDDING_MODEL = "gemini-embedding-001"


def load_embedding_model():
    """Create a Gemini client for generating embeddings."""

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )

    return genai.Client(api_key=GEMINI_API_KEY)


def generate_embeddings(texts, model, task_type="RETRIEVAL_DOCUMENT"):
    """Generate normalized embeddings for a list of texts."""

    if not texts:
        return np.empty((0, 3072), dtype=np.float32)

    response = model.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    embeddings = np.array(
        [item.values for item in response.embeddings],
        dtype=np.float32
    )

    # Normalize vectors so dot product can be used
    # as cosine similarity in the vector store.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings
