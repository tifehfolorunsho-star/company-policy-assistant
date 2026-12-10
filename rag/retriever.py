
from rag.embedding_engine import generate_embeddings


def retrieve_documents(
    question,
    model,
    vector_store,
    top_k=3,
    similarity_threshold=0.35
):
    """Find policy sections relevant to an employee's question."""

    question_embedding = generate_embeddings(
        [question],
        model,
        task_type="RETRIEVAL_QUERY"
    )[0]

    search_results = vector_store.search(
        question_embedding,
        top_k=top_k
    )

    relevant_documents = []

    for result in search_results:
        if result["similarity"] >= similarity_threshold:
            relevant_documents.append(result)

    return relevant_documents
