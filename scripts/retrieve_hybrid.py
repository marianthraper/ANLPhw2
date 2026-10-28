import json
import re
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
EMBEDDINGS_DIR = PROJECT_DIR / "data" / "embeddings"

CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
VECTORS_FILE = EMBEDDINGS_DIR / "vectors.npy"
METADATA_FILE = EMBEDDINGS_DIR / "metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
CANDIDATE_K = 50
RRF_K = 60


# --------------------------------------------------
# Tokenization for BM25
# --------------------------------------------------

def tokenize(text):
    return re.findall(
        r"\b[\w]+(?:['’-][\w]+)*\b",
        text.lower()
    )


# --------------------------------------------------
# Load chunks and embeddings
# --------------------------------------------------

def load_data():

    chunks = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    embeddings = np.load(VECTORS_FILE)

    metadata = []

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                metadata.append(json.loads(line))

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks does not match "
            "the number of embeddings."
        )

    if len(metadata) != len(embeddings):
        raise ValueError(
            "The number of metadata records does not match "
            "the number of embeddings."
        )

    # Ensure all three files refer to the same chunks
    for i, (chunk, item) in enumerate(zip(chunks, metadata)):

        if chunk["chunk_id"] != item["chunk_id"]:
            raise ValueError(
                f"Chunk order mismatch at index {i}: "
                f"{chunk['chunk_id']} != {item['chunk_id']}"
            )

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    return chunks, embeddings, metadata


# --------------------------------------------------
# Build BM25 index
# --------------------------------------------------

def build_bm25_index(chunks):

    corpus = [
        tokenize(chunk.get("text", ""))
        for chunk in chunks
    ]

    valid_indices = [
        i for i, tokens in enumerate(corpus)
        if tokens
    ]

    valid_corpus = [corpus[i] for i in valid_indices]

    bm25 = BM25Okapi(valid_corpus)

    print("BM25 index created.")

    return bm25, valid_indices


# --------------------------------------------------
# Dense retrieval
# --------------------------------------------------

def retrieve_dense(
    query,
    model,
    embeddings,
    candidate_k=50,
):

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    similarities = embeddings @ query_embedding

    candidate_k = min(candidate_k, len(similarities))

    ranked_indices = np.argsort(similarities)[::-1][:candidate_k]

    return [int(i) for i in ranked_indices]


# --------------------------------------------------
# Sparse retrieval
# --------------------------------------------------

def retrieve_sparse(
    query,
    bm25,
    valid_indices,
    candidate_k=50,
):

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    candidate_k = min(candidate_k, len(scores))

    ranked_positions = np.argsort(scores)[::-1][:candidate_k]

    # Convert BM25 corpus positions back to original chunk indices
    return [
        valid_indices[int(position)]
        for position in ranked_positions
    ]


# --------------------------------------------------
# Reciprocal Rank Fusion
# --------------------------------------------------

def reciprocal_rank_fusion(
    dense_ranking,
    sparse_ranking,
    metadata,
    top_k=5,
    rrf_k=60,
    max_chunks_per_document=2,
):

    rrf_scores = {}

    # Add contributions from dense retrieval
    for rank, index in enumerate(dense_ranking, start=1):

        rrf_scores[index] = (
            rrf_scores.get(index, 0.0)
            + 1.0 / (rrf_k + rank)
        )

    # Add contributions from BM25 retrieval
    for rank, index in enumerate(sparse_ranking, start=1):

        rrf_scores[index] = (
            rrf_scores.get(index, 0.0)
            + 1.0 / (rrf_k + rank)
        )

    # Rank chunks by their fused scores
    ranked_indices = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True,
    )

    results = []
    document_counts = {}

    for index in ranked_indices:

        document_id = metadata[index]["document_id"]

        count = document_counts.get(document_id, 0)

        if count >= max_chunks_per_document:
            continue

        result = metadata[index].copy()
        result["rrf_score"] = float(rrf_scores[index])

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
        print("RRF score:", round(result["rrf_score"], 6))
        print("URL:", result.get("url"))

        print("\nRetrieved text:")
        print(result.get("text", "")[:1000])


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    chunks, embeddings, metadata = load_data()

    bm25, valid_indices = build_bm25_index(chunks)

    model = SentenceTransformer(MODEL_NAME)

    while True:

        query = input(
            "\nEnter your question (or type 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        dense_ranking = retrieve_dense(
            query=query,
            model=model,
            embeddings=embeddings,
            candidate_k=CANDIDATE_K,
        )

        sparse_ranking = retrieve_sparse(
            query=query,
            bm25=bm25,
            valid_indices=valid_indices,
            candidate_k=CANDIDATE_K,
        )

        results = reciprocal_rank_fusion(
            dense_ranking=dense_ranking,
            sparse_ranking=sparse_ranking,
            metadata=metadata,
            top_k=TOP_K,
            rrf_k=RRF_K,
        )

        display_results(results)


if __name__ == "__main__":
    main()