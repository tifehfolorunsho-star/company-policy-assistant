
import sys
from pathlib import Path

# Add the main project folder to Python's search path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.embedding_engine import load_embedding_model, generate_embeddings
from rag.vector_store import VectorStore
from rag.retriever import retrieve_documents


# Sample policy passages
documents = [
    {"text": "Employees are entitled to annual leave."},
    {"text": "Employees can claim approved travel expenses."}
]

# Load the embedding model
print("Loading embedding model...")
model = load_embedding_model()

# Convert the sample passages into vectors
texts = [document["text"] for document in documents]
document_embeddings = generate_embeddings(texts, model)

# Create and fill the vector store
store = VectorStore()
store.add_documents(documents, document_embeddings)

# Ask an employee question
question = "What leave can employees take?"

# Retrieve relevant policy passages
results = retrieve_documents(
    question=question,
    model=model,
    vector_store=store,
    top_k=2,
    similarity_threshold=0.35
)

# Display the results
print("\nRelevant policy passages:")

if results:
    for result in results:
        print("Document:", result["document"]["text"])
        print("Similarity:", result["similarity"])
else:
    print("No relevant policy passages found.")
