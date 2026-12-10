
import sys
from pathlib import Path
from collections import Counter

# Add the main project folder to Python's search path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.document_loader import load_policy_documents


print("Loading company policy documents...")

documents = load_policy_documents()

# Count the unique policy documents.
document_ids = set(
    document["doc_id"] for document in documents
)

# Count how many sections belong to each policy.
sections_per_document = Counter(
    document["doc_id"] for document in documents
)

# Check the number of documents and sections.
assert len(document_ids) == 10, "Expected 10 policy documents."
assert len(documents) == 48, "Expected 48 policy sections."

# Check that every section has the required information.
for document in documents:
    assert document["doc_id"], "A document ID is missing."
    assert document["section"], "A section number is missing."
    assert document["section_title"], "A section title is missing."
    assert document["text"].strip(), "A section has empty text."

print("\nDOCUMENT LOADER TEST PASSED!")

print("Number of policy documents:", len(document_ids))
print("Number of sections:", len(documents))

print("\nSections per policy document:")

for doc_id, count in sorted(sections_per_document.items()):
    print(f"{doc_id}: {count} sections")

print("\nAll policy sections have the required information.")
