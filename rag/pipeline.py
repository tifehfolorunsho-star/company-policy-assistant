
import sys
from pathlib import Path

# Make the main project folder visible to Python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import the components we have already built
from rag.document_loader import load_policy_documents
from rag.chunker import chunk_text
from rag.embedding_engine import load_embedding_model, generate_embeddings
from rag.vector_store import VectorStore


def build_rag_pipeline(
    policy_dir="Policies",
    chunk_size=150,
    overlap=30
):
    """
    Load company policies, split them into chunks,
    generate embeddings, and store them for searching.
    """

    print("Loading policy documents...")
    documents = load_policy_documents(policy_dir)
    print("Policy sections loaded:", len(documents))

    print("\nSplitting policy sections into chunks...")
    all_chunks = []

    for document in documents:
        chunks = chunk_text(
            text=document["text"],
            doc_id=document["doc_id"],
            section=document["section"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk in chunks:
            chunk["policy_title"] = document["policy_title"]
            chunk["section_title"] = document["section_title"]

        all_chunks.extend(chunks)

    print("Total chunks created:", len(all_chunks))

    if not all_chunks:
        raise ValueError("No policy chunks were created.")

    print("\nLoading embedding model...")
    model = load_embedding_model()

    print("\nGenerating embeddings...")
    chunk_texts = [chunk["text"] for chunk in all_chunks]
    embeddings = generate_embeddings(chunk_texts, model)

    print("Embeddings generated:", embeddings.shape)

    print("\nAdding chunks to the vector store...")
    vector_store = VectorStore()
    vector_store.add_documents(all_chunks, embeddings)

    print("Chunks stored successfully!")

    return {
        "model": model,
        "vector_store": vector_store,
        "documents": documents,
        "chunks": all_chunks
    }


if __name__ == "__main__":
    pipeline = build_rag_pipeline()

    print("\nRAG PIPELINE BUILT SUCCESSFULLY!")
    print("Policy sections:", len(pipeline["documents"]))
    print("Policy chunks:", len(pipeline["chunks"]))
    print(
        "Stored vectors:",
        pipeline["vector_store"].embeddings.shape[0]
    )
