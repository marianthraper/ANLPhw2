import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

EMBEDDINGS_DIR = PROJECT_DIR / "data" / "embeddings"

VECTORS_FILE = EMBEDDINGS_DIR / "vectors.npy"
METADATA_FILE = EMBEDDINGS_DIR / "metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


# --------------------------------------------------
# Load embeddings and metadata
# --------------------------------------------------

def load_data():

    embeddings = np.load(VECTORS_FILE)

    metadata = []

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                metadata.append(json.loads(line))

    if len(embeddings) != len(metadata):
        raise ValueError(
            "The number of embeddings does not match "
            "the number of metadata records."
        )

    print("Total chunks:", len(metadata))
    print("Embedding shape:", embeddings.shape)

    return embeddings, metadata


# --------------------------------------------------
# Retrieve relevant chunks
# --------------------------------------------------

def retrieve(
    query,
    model,
    embeddings,
    metadata,
    top_k=5,
    max_chunks_per_document=2,
):
    # Embed the query
    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # Calculate cosine similarities
    similarities = embeddings @ query_embedding

    # Rank all chunks from highest to lowest similarity
    ranked_indices = np.argsort(similarities)[::-1]

    results = []
    document_counts = {}

    for index in ranked_indices:

        document_id = metadata[index]["document_id"]

        # Count how many chunks have already been selected
        count = document_counts.get(document_id, 0)

        if count >= max_chunks_per_document:
            continue

        result = metadata[index].copy()
        result["similarity_score"] = float(similarities[index])

        results.append(result)

        document_counts[document_id] = count + 1

        if len(results) == top_k:
            break

    return results


# --------------------------------------------------
# Display results
# --------------------------------------------------

def display_results(results):

    for rank, result in enumerate(results, start=1):

        print(f"\n{'=' * 60}")
        print(f"Result {rank}")
        print(f"{'=' * 60}")

        print("Title:", result.get("title"))
        print("Category:", result.get("category"))
        print("Similarity:", round(result["similarity_score"], 4))
        print("URL:", result.get("url"))

        print("\nRetrieved text:")
        print(result.get("text", "")[:1000])


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    embeddings, metadata = load_data()

    model = SentenceTransformer(MODEL_NAME)

    while True:

        query = input(
            "\nEnter your question (or type 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = retrieve(
            query=query,
            model=model,
            embeddings=embeddings,
            metadata=metadata,
            top_k=TOP_K,
        )

        display_results(results)


if __name__ == "__main__":
    main()