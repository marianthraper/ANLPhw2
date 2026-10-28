import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"

TOP_K = 5


# --------------------------------------------------
# Tokenization
# --------------------------------------------------

def tokenize(text):
    """
    Convert text to lowercase word tokens.

    Keeps words and numbers, including tokens containing
    apostrophes or hyphens.
    """
    return re.findall(
        r"\b[\w]+(?:['’-][\w]+)*\b",
        text.lower()
    )


# --------------------------------------------------
# Load document chunks
# --------------------------------------------------

def load_chunks():

    metadata = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                metadata.append(json.loads(line))

    if not metadata:
        raise ValueError("No chunks found in chunks.jsonl.")

    # Each entry in the corpus represents one document chunk.
    corpus = [
        tokenize(chunk.get("text", ""))
        for chunk in metadata
    ]

    # Remove empty chunks from the corpus while keeping
    # the corresponding metadata aligned.
    valid_data = [
        (tokens, chunk)
        for tokens, chunk in zip(corpus, metadata)
        if tokens
    ]

    corpus = [tokens for tokens, _ in valid_data]
    metadata = [chunk for _, chunk in valid_data]

    print("Total chunks:", len(metadata))

    return corpus, metadata


# --------------------------------------------------
# Build BM25 index
# --------------------------------------------------

def build_index(corpus):

    bm25 = BM25Okapi(corpus)

    print("BM25 index created.")

    return bm25


# --------------------------------------------------
# Retrieve relevant chunks
# --------------------------------------------------

def retrieve(
    query,
    bm25,
    metadata,
    top_k=5,
    max_chunks_per_document=2,
):
    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    # Calculate BM25 relevance scores for every chunk.
    scores = bm25.get_scores(query_tokens)

    # Rank chunks from highest to lowest BM25 score.
    ranked_indices = scores.argsort()[::-1]

    results = []
    document_counts = {}

    for index in ranked_indices:

        index = int(index)
        document_id = metadata[index]["document_id"]

        # Avoid allowing one document to dominate the results.
        count = document_counts.get(document_id, 0)

        if count >= max_chunks_per_document:
            continue

        result = metadata[index].copy()
        result["bm25_score"] = float(scores[index])

        results.append(result)

        document_counts[document_id] = count + 1

        if len(results) == top_k:
            break

    return results


# --------------------------------------------------
# Display results
# --------------------------------------------------

def display_results(results):

    if not results:
        print("No results found.")
        return

    for rank, result in enumerate(results, start=1):

        print(f"\n{'=' * 60}")
        print(f"Result {rank}")
        print(f"{'=' * 60}")

        print("Title:", result.get("title"))
        print("Category:", result.get("category"))
        print("BM25 score:", round(result["bm25_score"], 4))
        print("URL:", result.get("url"))

        print("\nRetrieved text:")
        print(result.get("text", "")[:1000])


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    corpus, metadata = load_chunks()

    bm25 = build_index(corpus)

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
            bm25=bm25,
            metadata=metadata,
            top_k=TOP_K,
        )

        display_results(results)


if __name__ == "__main__":
    main()