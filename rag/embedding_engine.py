from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-miniLM-L6-v2"

def load_embedding_model():
    model = SentenceTransformer(MODEL_NAME)
    return model
def generate_embeddings(texts,model):
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return embeddings
if __name__ == "__main__":
    # Example company policy sentences
    sample_texts = [
        "Employees are entitled to 25 working days of annual leave.",
        "Employees must request leave two weeks in advance.",
        "The company provides medical insurance to eligible employees."
    ]

    print("Loading embedding model...")
    model = load_embedding_model()

    print("Converting policy text into embeddings...")
    embeddings = generate_embeddings(sample_texts, model)

    print("\nEmbedding process successful!")
    print("Number of sentences:", len(sample_texts))
    print("Embedding shape:", embeddings.shape)
    print("First embedding preview:", embeddings[0][:5])
