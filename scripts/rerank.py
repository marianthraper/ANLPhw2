

from sentence_transformers import CrossEncoder


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class DocumentReranker:
    def __init__(
        self,
        model_name=DEFAULT_RERANKER_MODEL,
        device=None,
    ):
        """
        Initialize the cross-encoder.

        Args:
            model_name: Hugging Face cross-encoder model ID.
            device: 'cpu', 'mps', or 'cuda'. If None, the library
                    selects the device automatically.
        """
        print(f"Loading reranker: {model_name}")

        if device is None:
            self.model = CrossEncoder(model_name)
        else:
            self.model = CrossEncoder(model_name, device=device)

        print("Reranker loaded successfully.")

    def rerank(self, query, candidates, top_k=5, batch_size=16):
        """
        Rerank candidate chunks for a question.

        Args:
            query: User question.
            candidates: List of chunk dictionaries containing 'text'.
            top_k: Number of chunks to return.
            batch_size: Number of question-chunk pairs scored per batch.

        Returns:
            List of chunk dictionaries ordered by cross-encoder score.
            Each returned dictionary includes a 'reranker_score' field.
        """
        if not candidates or top_k <= 0:
            return []

        pairs = [
            (query, str(chunk.get("text", "")))
            for chunk in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

        ranked = sorted(
            zip(scores, candidates),
            key=lambda item: float(item[0]),
            reverse=True,
        )

        results = []
        seen_documents = set()

        for score, chunk in ranked:
            chunk_copy = dict(chunk)

            # Avoid allowing multiple chunks from one source document
            # to dominate the final context.
            document_id = chunk_copy.get("document_id")

            if document_id is not None:
                if document_id in seen_documents:
                    continue
                seen_documents.add(document_id)

            chunk_copy["reranker_score"] = float(score)
            results.append(chunk_copy)

            if len(results) >= top_k:
                break

        return results