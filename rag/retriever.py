
from rag.embedding_engine import generate_embeddings


def retrieve_documents(
    question,
    model,
    vector_store,
    top_k=3,
    similarity_threshold=0.35
):
    # Convert the employee's question into a numerical vector.
    question_embedding = generate_embeddings(
        [question], model
    )[0]

    # Search the vector store for similar policy passages.
    search_results = vector_store.search(
        question_embedding,
        top_k=top_k
    )

    # Keep only results that meet our similarity threshold.
    relevant_documents = []

    for result in search_results:
        if result["similarity"] >= similarity_threshold:
            relevant_documents.append(result)

    return relevant_documents
