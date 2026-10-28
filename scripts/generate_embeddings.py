import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "embeddings"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    # Load chunks
    chunks = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError("No chunks found. Run chunk_documents.py first.")

    print("Total chunks:", len(chunks))

    # Load embedding model
    model = SentenceTransformer(MODEL_NAME)

    print("Model maximum sequence length:", model.max_seq_length)

    # Extract chunk text
    texts = [chunk["text"] for chunk in chunks]

    # Generate embeddings
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save vectors
    np.save(
        OUTPUT_DIR / "vectors.npy",
        embeddings,
    )

    # Save corresponding metadata in the same order
    with open(
        OUTPUT_DIR / "metadata.jsonl",
        "w",
        encoding="utf-8",
    ) as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print("\nEmbedding generation complete!")
    print("Embedding shape:", embeddings.shape)
    print("Embedding data type:", embeddings.dtype)
    print("Vectors saved to:", OUTPUT_DIR / "vectors.npy")
    print("Metadata saved to:", OUTPUT_DIR / "metadata.jsonl")


if __name__ == "__main__":
    main()