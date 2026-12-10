
import sys
from pathlib import Path

# Add the main project folder to Python's search path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.chunker import chunk_text


# Sample policy passage for testing.
sample_text = """
All permanent employees are entitled to annual leave.
Employees must submit their leave requests at least two weeks
before their intended leave date.
Annual leave must be approved by the employee's manager.

Employees should discuss their planned leave dates with their
manager before submitting a formal request.
The company encourages employees to use their annual leave
during the year in which it is earned.

Employees must ensure that their work responsibilities are
properly handed over before beginning their leave.
Managers are responsible for reviewing leave requests and
ensuring that business operations are not disrupted.
""" * 5


# Divide the sample text into chunks.
chunks = chunk_text(
    text=sample_text,
    doc_id="01_annual_leave_policy",
    section="2",
    chunk_size=150,
    overlap=30
)


# Display the results.
print("Number of chunks created:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\nCHUNK {index}")
    print("Document ID:", chunk["doc_id"])
    print("Section:", chunk["section"])
    print("Text:", chunk["text"])
    print("-" * 50)
