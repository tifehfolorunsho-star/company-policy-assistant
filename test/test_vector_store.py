
import sys
from pathlib import Path

# Tell Python where the main project folder is.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.vector_store import VectorStore
from rag.embedding_engine import load_embedding_model, generate_embeddings


# Sample documents for testing
documents = [
    {"text": "Employees are entitled to annual leave."},
    {"text": "Employees can claim approved travel expenses."}
]

# Load our embedding model
print("Loading embedding model...")
model = load_embedding_model()

# Convert sample documents into vectors
texts = [document["text"] for document in documents]
document_embeddings = generate_embeddings(texts, model)

# Create the vector store
store = VectorStore()

# Store the documents and their vectors
store.add_documents(documents, document_embeddings)

# Create a question
question = "What leave can employees take?"

# Convert the question into a vector
question_embedding = generate_embeddings([question], model)[0]

# Search for the most relevant documents
results = store.search(question_embedding, top_k=2)

# Display the results
print("\nSearch results:")

for result in results:
    print("Document:", result["document"]["text"])
    print("Similarity:", result["similarity"])
