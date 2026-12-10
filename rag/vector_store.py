
import numpy as np


class VectorStore:
    def __init__(self):
        self.documents = []
        self.embeddings = None

    def add_documents(self, documents, embeddings):
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if len(documents) != len(embeddings):
            raise ValueError("The number of documents and embeddings must match.")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if len(documents) == 0:
            return

        if self.embeddings is None:
            self.embeddings = embeddings
        else:
            if embeddings.shape[1] != self.embeddings.shape[1]:
                raise ValueError("Embedding dimensions do not match.")

            self.embeddings = np.vstack([self.embeddings, embeddings])

        self.documents.extend(documents)

    def search(self, query_embedding, top_k=3):
        if not self.documents:
            return []

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_embedding = np.asarray(
            query_embedding, dtype=np.float32
        ).reshape(-1)

        if query_embedding.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimensions do not match.")

        similarities = self.embeddings @ query_embedding
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []

        for index in top_indices:
            results.append({
                "document": self.documents[index],
                "similarity": float(similarities[index])
            })

        return results
