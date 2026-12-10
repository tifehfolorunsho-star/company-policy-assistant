
import re


def chunk_text(text, doc_id, section, chunk_size=150, overlap=30):
    """
    Divide policy text into smaller chunks.

    Each chunk keeps its document ID and section number.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be zero or greater and smaller than chunk size."
        )

    # Remove unnecessary extra spaces.
    words = re.findall(r"\S+", text)

    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        # Get the words for this chunk.
        chunk = " ".join(words[start:end])

        chunks.append({
            "doc_id": doc_id,
            "section": str(section),
            "text": chunk
        })

        # Move forward while keeping some words from the previous chunk.
        start += chunk_size - overlap

    return chunks
