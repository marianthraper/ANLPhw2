# # import json
# # import re
# # import time
# # import unicodedata
# # from pathlib import Path

# # import numpy as np
# # from rank_bm25 import BM25Okapi
# # from sentence_transformers import SentenceTransformer


# # # --------------------------------------------------
# # # Configuration
# # # --------------------------------------------------

# # ROOT = Path(__file__).resolve().parent.parent

# # QUESTIONS_PATH = ROOT / "data" / "evaluation" / "private_data.json"
# # CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
# # VECTORS_PATH = ROOT / "data" / "embeddings" / "vectors.npy"
# # METADATA_PATH = ROOT / "data" / "embeddings" / "metadata.jsonl"

# # OUTPUT_DIR = ROOT / "results"

# # MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# # TOP_K = 5
# # RRF_K = 60
# # MAX_CHUNKS_PER_DOCUMENT = 2


# # # --------------------------------------------------
# # # File loading
# # # --------------------------------------------------

# # def load_jsonl(path):
# #     with open(path, "r", encoding="utf-8") as f:
# #         return [json.loads(line) for line in f if line.strip()]


# # def load_questions(path):
# #     with open(path, "r", encoding="utf-8") as f:
# #         return json.load(f)


# # def load_data():
# #     questions = load_questions(QUESTIONS_PATH)
# #     chunks = load_jsonl(CHUNKS_PATH)
# #     metadata = load_jsonl(METADATA_PATH)
# #     embeddings = np.load(VECTORS_PATH)

# #     if len(chunks) != len(metadata):
# #         raise ValueError(
# #             f"Chunk/metadata count mismatch: "
# #             f"{len(chunks)} vs {len(metadata)}"
# #         )

# #     if len(chunks) != len(embeddings):
# #         raise ValueError(
# #             f"Chunk/embedding count mismatch: "
# #             f"{len(chunks)} vs {len(embeddings)}"
# #         )

# #     # Confirm that metadata and embeddings refer to the same chunks.
# #     for i, (chunk, meta) in enumerate(zip(chunks, metadata)):
# #         if (
# #             chunk.get("chunk_id") is not None
# #             and meta.get("chunk_id") is not None
# #             and chunk["chunk_id"] != meta["chunk_id"]
# #         ):
# #             raise ValueError(
# #                 f"Chunk order mismatch at index {i}: "
# #                 f"{chunk['chunk_id']} vs {meta['chunk_id']}"
# #             )

# #     print(f"Loaded {len(questions)} questions")
# #     print(f"Loaded {len(chunks)} chunks")
# #     print(f"Embedding shape: {embeddings.shape}")

# #     return questions, chunks, metadata, embeddings


# # # --------------------------------------------------
# # # Text processing and answer matching
# # # --------------------------------------------------

# # def tokenize(text):
# #     return re.findall(
# #         r"\b[\w]+(?:['’-][\w]+)*\b",
# #         text.lower()
# #     )


# # def normalize_text(text):
# #     text = unicodedata.normalize("NFKD", str(text))
# #     text = "".join(
# #         char for char in text
# #         if not unicodedata.combining(char)
# #     )
# #     text = text.lower()
# #     text = re.sub(r"[^\w]+", " ", text)
# #     return re.sub(r"\s+", " ", text).strip()


# # def contains_answer(text, answers):
# #     """
# #     Approximate answer matching.

# #     Checks whether at least one reference answer occurs in
# #     the retrieved chunk. This does not detect paraphrases.
# #     """
# #     normalized_text = normalize_text(text)

# #     for answer in answers:
# #         normalized_answer = normalize_text(answer)

# #         if not normalized_answer:
# #             continue

# #         # Match whole normalized phrases rather than arbitrary
# #         # substrings. For example, "1" should not match "1981".
# #         pattern = (
# #             r"(?<!\w)"
# #             + re.escape(normalized_answer)
# #             + r"(?!\w)"
# #         )

# #         if re.search(pattern, normalized_text):
# #             return True

# #     return False


# # # --------------------------------------------------
# # # Ranking utilities
# # # --------------------------------------------------

# # def apply_document_limit(ranked_indices, metadata):
# #     """
# #     Keep the ranking order while allowing at most a specified
# #     number of chunks from each document.
# #     """
# #     results = []
# #     document_counts = {}

# #     for idx in ranked_indices:
# #         document_id = metadata[idx].get(
# #             "document_id",
# #             metadata[idx].get("chunk_id", str(idx))
# #         )

# #         count = document_counts.get(document_id, 0)

# #         if count >= MAX_CHUNKS_PER_DOCUMENT:
# #             continue

# #         results.append(int(idx))
# #         document_counts[document_id] = count + 1

# #     return results


# # def linear_combination_fusion(
# #     dense_scores,
# #     sparse_scores,
# #     alpha=0.5
# # ):
# #     """
# #     Linear Combination Fusion:
# #     Normalizes dense and sparse scores to [0, 1] using min-max scaling,
# #     then computes: score(d) = alpha * norm_dense(d) + (1 - alpha) * norm_sparse(d)
# #     """
# #     d_min, d_max = np.min(dense_scores), np.max(dense_scores)
# #     dense_norm = (dense_scores - d_min) / (d_max - d_min + 1e-9)
    
# #     # Filter out -inf or non-finite sparse scores
# #     s_finite = np.where(np.isneginf(sparse_scores), 0.0, sparse_scores)
# #     s_min, s_max = np.min(s_finite), np.max(s_finite)
# #     sparse_norm = (s_finite - s_min) / (s_max - s_min + 1e-9)
    
# #     fused_scores = alpha * dense_norm + (1.0 - alpha) * sparse_norm
# #     ranking = np.argsort(fused_scores)[::-1].tolist()
# #     score_dict = {idx: float(fused_scores[idx]) for idx in range(len(fused_scores))}
# #     return ranking, score_dict


# # def reciprocal_rank_fusion(
# #     dense_ranking,
# #     sparse_ranking,
# #     rrf_k=RRF_K
# # ):
# #     """
# #     Reciprocal Rank Fusion:
# #     score(d) = sum(1 / (rrf_k + rank(d)))
# #     """
# #     scores = {}

# #     for rank, idx in enumerate(dense_ranking, start=1):
# #         scores[idx] = scores.get(idx, 0.0) + (
# #             1.0 / (rrf_k + rank)
# #         )

# #     for rank, idx in enumerate(sparse_ranking, start=1):
# #         scores[idx] = scores.get(idx, 0.0) + (
# #             1.0 / (rrf_k + rank)
# #         )

# #     return sorted(
# #         scores,
# #         key=lambda idx: scores[idx],
# #         reverse=True
# #     ), scores


# # # --------------------------------------------------
# # # Evaluation
# # # --------------------------------------------------

# # def evaluate():
# #     questions, chunks, metadata, embeddings = load_data()

# #     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# #     # Build BM25 index.
# #     tokenized_chunks = [
# #         tokenize(chunk.get("text", ""))
# #         for chunk in chunks
# #     ]

# #     valid_sparse_indices = [
# #         i for i, tokens in enumerate(tokenized_chunks)
# #         if tokens
# #     ]

# #     bm25_corpus = [
# #         tokenized_chunks[i]
# #         for i in valid_sparse_indices
# #     ]

# #     bm25 = BM25Okapi(bm25_corpus)

# #     # Load the embedding model once.
# #     model = SentenceTransformer(MODEL_NAME)

# #     # Ensure vectors are compatible with cosine similarity.
# #     embeddings = np.asarray(embeddings, dtype=np.float32)

# #     embedding_norms = np.linalg.norm(
# #         embeddings, axis=1, keepdims=True
# #     )
# #     embeddings = embeddings / np.maximum(
# #         embedding_norms, 1e-12
# #     )

# #     all_results = {
# #         "dense": [],
# #         "sparse": [],
# #         "hybrid_rrf": [],
# #         "hybrid_linear": []
# #     }

# #     retrieval_times = {
# #         "dense": [],
# #         "sparse": [],
# #         "hybrid_rrf": [],
# #         "hybrid_linear": []
# #     }

# #     for question_item in questions:
# #         question_id = question_item["id"]
# #         question = question_item["question"]
# #         answers = question_item.get("answers", [])

# #         # ------------------------------------------
# #         # Dense retrieval
# #         # ------------------------------------------

# #         start = time.perf_counter()

# #         query_embedding = model.encode(
# #             question,
# #             convert_to_numpy=True,
# #             normalize_embeddings=True
# #         ).astype(np.float32)

# #         dense_scores = embeddings @ query_embedding

# #         dense_ranking = np.argsort(
# #             dense_scores
# #         )[::-1].tolist()

# #         retrieval_times["dense"].append(
# #             time.perf_counter() - start
# #         )

# #         # ------------------------------------------
# #         # Sparse retrieval: BM25
# #         # ------------------------------------------

# #         start = time.perf_counter()

# #         query_tokens = tokenize(question)

# #         sparse_scores_valid = bm25.get_scores(query_tokens)

# #         sparse_scores = np.full(
# #             len(chunks), -np.inf, dtype=np.float32
# #         )

# #         for corpus_idx, chunk_idx in enumerate(
# #             valid_sparse_indices
# #         ):
# #             sparse_scores[chunk_idx] = (
# #                 sparse_scores_valid[corpus_idx]
# #             )

# #         sparse_ranking = np.argsort(
# #             sparse_scores
# #         )[::-1].tolist()

# #         retrieval_times["sparse"].append(
# #             time.perf_counter() - start
# #         )

# #         # ------------------------------------------
# #         # Hybrid retrieval: RRF
# #         # ------------------------------------------

# #         start = time.perf_counter()

# #         rrf_ranking, rrf_scores = (
# #             reciprocal_rank_fusion(
# #                 dense_ranking,
# #                 sparse_ranking
# #             )
# #         )

# #         retrieval_times["hybrid_rrf"].append(
# #             time.perf_counter() - start
# #         )

# #         # ------------------------------------------
# #         # Hybrid retrieval: Linear Combination
# #         # ------------------------------------------

# #         start = time.perf_counter()

# #         linear_ranking, linear_scores = (
# #             linear_combination_fusion(
# #                 dense_scores,
# #                 sparse_scores,
# #                 alpha=0.5
# #             )
# #         )

# #         retrieval_times["hybrid_linear"].append(
# #             time.perf_counter() - start
# #         )

# #         # ------------------------------------------
# #         # Collect top-k results and metrics
# #         # ------------------------------------------

# #         rankings = {
# #             "dense": (dense_ranking, dense_scores),
# #             "sparse": (sparse_ranking, sparse_scores),
# #             "hybrid_rrf": (rrf_ranking, rrf_scores),
# #             "hybrid_linear": (linear_ranking, linear_scores)
# #         }

# #         for method, (ranking, score_lookup) in rankings.items():
# #             limited_ranking = apply_document_limit(
# #                 ranking, metadata
# #             )

# #             top_indices = limited_ranking[:TOP_K]

# #             retrieved_chunks = []
# #             first_answer_rank = None

# #             for rank, idx in enumerate(
# #                 top_indices, start=1
# #             ):
# #                 chunk = chunks[idx]
# #                 meta = metadata[idx]

# #                 text = chunk.get(
# #                     "text",
# #                     meta.get("text", "")
# #                 )

# #                 answer_found = contains_answer(
# #                     text, answers
# #                 )

# #                 if (
# #                     answer_found
# #                     and first_answer_rank is None
# #                 ):
# #                     first_answer_rank = rank

# #                 if isinstance(score_lookup, dict):
# #                     score = float(score_lookup.get(idx, 0.0))
# #                 else:
# #                     score = float(score_lookup[idx])

# #                 retrieved_chunks.append({
# #                     "rank": rank,
# #                     "chunk_id": meta.get(
# #                         "chunk_id",
# #                         chunk.get("chunk_id")
# #                     ),
# #                     "document_id": meta.get(
# #                         "document_id",
# #                         chunk.get("document_id")
# #                     ),
# #                     "title": meta.get(
# #                         "title",
# #                         chunk.get("title", "")
# #                     ),
# #                     "url": meta.get(
# #                         "url",
# #                         chunk.get("url", "")
# #                     ),
# #                     "score": score,
# #                     "answer_string_match": answer_found,
# #                     "text": text
# #                 })

# #             all_results[method].append({
# #                 "id": question_id,
# #                 "question": question,
# #                 "answers": answers,
# #                 "retrieved_chunks": retrieved_chunks,
# #                 "answer_hit_at_5": (
# #                     first_answer_rank is not None
# #                 ),
# #                 "first_answer_rank": first_answer_rank,
# #                 "reciprocal_rank": (
# #                     1.0 / first_answer_rank
# #                     if first_answer_rank is not None
# #                     else 0.0
# #                 )
# #             })

# #         if int(question_id) % 25 == 0:
# #             print(f"Processed question {question_id}")

# #     # ----------------------------------------------
# #     # Summarize metrics
# #     # ----------------------------------------------

# #     metrics = {}

# #     for method, results in all_results.items():
# #         total = len(results)

# #         hit_count = sum(
# #             result["answer_hit_at_5"]
# #             for result in results
# #         )

# #         mrr = sum(
# #             result["reciprocal_rank"]
# #             for result in results
# #         ) / total if total else 0.0

# #         metrics[method] = {
# #             "question_count": total,
# #             "answer_hit_at_5": (
# #                 hit_count / total if total else 0.0
# #             ),
# #             "answer_hit_count": hit_count,
# #             "mrr_at_5": mrr,
# #             "average_retrieval_time_ms": (
# #                 1000.0
# #                 * np.mean(retrieval_times[method])
# #             )
# #         }

# #     # Save individual results.
# #     for method, results in all_results.items():
# #         output_path = OUTPUT_DIR / f"{method}_results.json"

# #         with open(output_path, "w", encoding="utf-8") as f:
# #             json.dump(results, f, indent=2, ensure_ascii=False)

# #     metrics_path = OUTPUT_DIR / "retrieval_metrics.json"

# #     with open(metrics_path, "w", encoding="utf-8") as f:
# #         json.dump(metrics, f, indent=2)

# #     # Print a compact comparison.
# #     print("\n===== RETRIEVAL EVALUATION =====")

# #     print(
# #         f"{'Method':<12}"
# #         f"{'Answer Hit@5':>15}"
# #         f"{'MRR@5':>12}"
# #         f"{'Time (ms)':>13}"
# #     )

# #     for method, values in metrics.items():
# #         print(
# #             f"{method:<12}"
# #             f"{values['answer_hit_at_5']:>14.2%}"
# #             f"{values['mrr_at_5']:>12.4f}"
# #             f"{values['average_retrieval_time_ms']:>13.2f}"
# #         )

# #     print(f"\nDetailed results saved to: {OUTPUT_DIR}")


# # if __name__ == "__main__":
# #     evaluate()

# import itertools
# import json
# import re
# import time
# import unicodedata
# from pathlib import Path

# import numpy as np
# from rank_bm25 import BM25Okapi
# from sentence_transformers import SentenceTransformer


# # --------------------------------------------------
# # Configuration
# # --------------------------------------------------

# ROOT = Path(__file__).resolve().parent.parent

# QUESTIONS_PATH = ROOT / "data" / "evaluation" / "private_data.json"
# CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
# VECTORS_PATH = ROOT / "data" / "embeddings" / "vectors.npy"
# METADATA_PATH = ROOT / "data" / "embeddings" / "metadata.jsonl"

# OUTPUT_DIR = ROOT / "results"

# MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# TOP_K = 5
# RRF_K = 60
# MAX_CHUNKS_PER_DOCUMENT = 2

# # Exact-title lookup (CMOA artwork questions)
# TITLE_METHOD = "hybrid_linear_title"
# TITLE_DOC_PREFIX = "cmoa_collection"   # document_ids that hold artwork records
# MAX_FORCED_TITLE_CHUNKS = 3
# SPILL_CHARS = 160   # if a Title line is this close to a chunk's end, also pull the next chunk


# # --------------------------------------------------
# # File loading
# # --------------------------------------------------

# def load_jsonl(path):
#     with open(path, "r", encoding="utf-8") as f:
#         return [json.loads(line) for line in f if line.strip()]


# def load_questions(path):
#     with open(path, "r", encoding="utf-8") as f:
#         return json.load(f)


# def load_data():
#     questions = load_questions(QUESTIONS_PATH)
#     chunks = load_jsonl(CHUNKS_PATH)
#     metadata = load_jsonl(METADATA_PATH)
#     embeddings = np.load(VECTORS_PATH)

#     if len(chunks) != len(metadata):
#         raise ValueError(
#             f"Chunk/metadata count mismatch: "
#             f"{len(chunks)} vs {len(metadata)}"
#         )

#     if len(chunks) != len(embeddings):
#         raise ValueError(
#             f"Chunk/embedding count mismatch: "
#             f"{len(chunks)} vs {len(embeddings)}"
#         )

#     # Confirm that metadata and embeddings refer to the same chunks.
#     for i, (chunk, meta) in enumerate(zip(chunks, metadata)):
#         if (
#             chunk.get("chunk_id") is not None
#             and meta.get("chunk_id") is not None
#             and chunk["chunk_id"] != meta["chunk_id"]
#         ):
#             raise ValueError(
#                 f"Chunk order mismatch at index {i}: "
#                 f"{chunk['chunk_id']} vs {meta['chunk_id']}"
#             )

#     print(f"Loaded {len(questions)} questions")
#     print(f"Loaded {len(chunks)} chunks")
#     print(f"Embedding shape: {embeddings.shape}")

#     return questions, chunks, metadata, embeddings


# # --------------------------------------------------
# # Text processing and answer matching
# # --------------------------------------------------

# # En/em dashes -> hyphen (corpus writes seasons as "2026-27"),
# # curly quotes/apostrophes -> straight.
# _CHAR_MAP = str.maketrans({
#     "\u2013": "-", "\u2014": "-", "\u2212": "-",
#     "\u2018": "'", "\u2019": "'",
#     "\u201c": '"', "\u201d": '"', "\u201e": '"',
# })
# _DASH_MAP = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2212": "-"})
# _MOJIBAKE_RE = re.compile("\u00e2\u20ac|\u00c3|\u00c2")


# def fix_mojibake(text):
#     """Undo UTF-8-read-as-cp1252 garbling (e.g. 'â€œ' -> '“'). No-op on clean text."""
#     if not isinstance(text, str):
#         return text
#     for _ in range(2):
#         if not _MOJIBAKE_RE.search(text):
#             break
#         try:
#             raw = bytearray()
#             for ch in text:
#                 try:
#                     raw += ch.encode("cp1252")
#                 except UnicodeEncodeError:
#                     raw += ch.encode("latin-1")
#             fixed = bytes(raw).decode("utf-8")
#         except (UnicodeEncodeError, UnicodeDecodeError):
#             break
#         if fixed == text:
#             break
#         text = fixed
#     return text


# def normalize_query(text):
#     """Query-side cleanup used for BOTH the dense and sparse query."""
#     return fix_mojibake(text).translate(_DASH_MAP)


# def tokenize(text):
#     # Used for both the corpus and the query, so punctuation variants
#     # (en dash vs hyphen, curly vs straight apostrophe) always agree.
#     return re.findall(
#         r"\b[\w]+(?:['-][\w]+)*\b",
#         text.translate(_CHAR_MAP).lower()
#     )


# def normalize_text(text):
#     text = unicodedata.normalize("NFKD", str(text))
#     text = "".join(
#         char for char in text
#         if not unicodedata.combining(char)
#     )
#     text = text.lower()
#     text = re.sub(r"[^\w]+", " ", text)
#     return re.sub(r"\s+", " ", text).strip()


# def norm_key(text):
#     """Casefold, straighten quotes/dashes, collapse whitespace (for title matching)."""
#     text = str(text).translate(_CHAR_MAP).casefold()
#     return re.sub(r"\s+", " ", text).strip()


# def text_key(text):
#     """Cheap identity key for detecting duplicate chunk text."""
#     return hash(re.sub(r"\s+", " ", text).strip().lower())


# def contains_answer(text, answers):
#     """
#     Approximate answer matching.

#     Checks whether at least one reference answer occurs in
#     the retrieved chunk. This does not detect paraphrases.
#     """
#     normalized_text = normalize_text(text)

#     for answer in answers:
#         normalized_answer = normalize_text(answer)

#         if not normalized_answer:
#             continue

#         # Match whole normalized phrases rather than arbitrary
#         # substrings. For example, "1" should not match "1981".
#         pattern = (
#             r"(?<!\w)"
#             + re.escape(normalized_answer)
#             + r"(?!\w)"
#         )

#         if re.search(pattern, normalized_text):
#             return True

#     return False


# # --------------------------------------------------
# # Exact-title lookup for CMOA artwork questions
# # --------------------------------------------------

# _TITLE_LINE_RE = re.compile(r"^Title:\s*(.+?)\s*$", re.MULTILINE)


# def build_title_index(chunks, metadata):
#     """
#     Map normalized artwork title -> chunk indices whose text contains a
#     'Title: <title>' line. Also records a 'spill' chunk when the Title line
#     sits at the very end of a chunk (the record continues in the next one).
#     """
#     index = {}
#     spill = {}

#     for i, (chunk, meta) in enumerate(zip(chunks, metadata)):
#         doc_id = str(meta.get("document_id", chunk.get("document_id", "")))
#         if not doc_id.startswith(TITLE_DOC_PREFIX):
#             continue

#         text = chunk.get("text", meta.get("text", ""))

#         for match in _TITLE_LINE_RE.finditer(text):
#             key = norm_key(match.group(1))
#             bucket = index.setdefault(key, [])
#             if i not in bucket:
#                 bucket.append(i)

#             near_end = len(text) - match.start() < SPILL_CHARS
#             if near_end and i + 1 < len(chunks):
#                 next_doc = str(
#                     metadata[i + 1].get(
#                         "document_id", chunks[i + 1].get("document_id", "")
#                     )
#                 )
#                 if next_doc == doc_id:
#                     spill[i] = i + 1

#     return index, spill


# def extract_quoted_title(question):
#     """Text between the first and last double quote, or None."""
#     q = question.translate(_CHAR_MAP)
#     first, last = q.find('"'), q.rfind('"')
#     if first == -1 or last <= first:
#         return None
#     return q[first + 1:last].strip() or None


# def forced_title_indices(question, title_index, spill, score_lookup):
#     """
#     For a 'Carnegie Museum of Art ... "<title>"' question, return
#     (title, chunk indices that contain that exact title), best-scoring first.
#     Returns (None, []) when the question is not of that form.
#     """
#     if "carnegie museum of art" not in norm_key(question):
#         return None, []

#     title = extract_quoted_title(question)
#     if not title:
#         return None, []

#     matches = title_index.get(norm_key(title), [])
#     matches = sorted(matches, key=lambda i: score_lookup[i], reverse=True)

#     forced = []
#     for i in matches:
#         for j in (i, spill.get(i)):
#             if j is not None and j not in forced:
#                 forced.append(j)

#     return title, forced[:MAX_FORCED_TITLE_CHUNKS]


# # --------------------------------------------------
# # Ranking utilities
# # --------------------------------------------------

# def apply_document_limit(
#     ranked_indices,
#     metadata,
#     text_keys,
#     limit=TOP_K,
#     prefix=()
# ):
#     """
#     Keep the ranking order while
#       * putting any `prefix` indices first,
#       * allowing at most MAX_CHUNKS_PER_DOCUMENT chunks per document,
#       * skipping chunks whose text is identical to one already kept
#         (the corpus contains duplicate copies of some documents),
#       * stopping once `limit` chunks are collected.
#     """
#     results = []
#     document_counts = {}
#     seen_indices = set()
#     seen_texts = set()

#     for idx in itertools.chain(prefix, ranked_indices):
#         idx = int(idx)

#         if idx in seen_indices:
#             continue
#         seen_indices.add(idx)

#         if text_keys[idx] in seen_texts:
#             continue

#         document_id = metadata[idx].get(
#             "document_id",
#             metadata[idx].get("chunk_id", str(idx))
#         )

#         count = document_counts.get(document_id, 0)

#         if count >= MAX_CHUNKS_PER_DOCUMENT:
#             continue

#         results.append(idx)
#         seen_texts.add(text_keys[idx])
#         document_counts[document_id] = count + 1

#         if len(results) >= limit:
#             break

#     return results


# def linear_combination_fusion(
#     dense_scores,
#     sparse_scores,
#     alpha=0.5
# ):
#     """
#     Linear Combination Fusion:
#     Normalizes dense and sparse scores to [0, 1] using min-max scaling,
#     then computes: score(d) = alpha * norm_dense(d) + (1 - alpha) * norm_sparse(d)
#     """
#     d_min, d_max = np.min(dense_scores), np.max(dense_scores)
#     dense_norm = (dense_scores - d_min) / (d_max - d_min + 1e-9)

#     # Filter out -inf or non-finite sparse scores
#     s_finite = np.where(np.isneginf(sparse_scores), 0.0, sparse_scores)
#     s_min, s_max = np.min(s_finite), np.max(s_finite)
#     sparse_norm = (s_finite - s_min) / (s_max - s_min + 1e-9)

#     fused_scores = alpha * dense_norm + (1.0 - alpha) * sparse_norm
#     ranking = np.argsort(fused_scores)[::-1].tolist()
#     score_dict = {idx: float(fused_scores[idx]) for idx in range(len(fused_scores))}
#     return ranking, score_dict


# def reciprocal_rank_fusion(
#     dense_ranking,
#     sparse_ranking,
#     rrf_k=RRF_K
# ):
#     """
#     Reciprocal Rank Fusion:
#     score(d) = sum(1 / (rrf_k + rank(d)))
#     """
#     scores = {}

#     for rank, idx in enumerate(dense_ranking, start=1):
#         scores[idx] = scores.get(idx, 0.0) + (
#             1.0 / (rrf_k + rank)
#         )

#     for rank, idx in enumerate(sparse_ranking, start=1):
#         scores[idx] = scores.get(idx, 0.0) + (
#             1.0 / (rrf_k + rank)
#         )

#     return sorted(
#         scores,
#         key=lambda idx: scores[idx],
#         reverse=True
#     ), scores


# # --------------------------------------------------
# # Evaluation
# # --------------------------------------------------

# def evaluate():
#     questions, chunks, metadata, embeddings = load_data()

#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#     # Build BM25 index.
#     tokenized_chunks = [
#         tokenize(chunk.get("text", ""))
#         for chunk in chunks
#     ]

#     valid_sparse_indices = [
#         i for i, tokens in enumerate(tokenized_chunks)
#         if tokens
#     ]

#     bm25_corpus = [
#         tokenized_chunks[i]
#         for i in valid_sparse_indices
#     ]

#     bm25 = BM25Okapi(bm25_corpus)

#     # Duplicate-text keys and exact-title index.
#     text_keys = [
#         text_key(chunk.get("text", meta.get("text", "")))
#         for chunk, meta in zip(chunks, metadata)
#     ]
#     title_index, title_spill = build_title_index(chunks, metadata)
#     print(f"Title index: {len(title_index)} distinct artwork titles")

#     # Load the embedding model once.
#     model = SentenceTransformer(MODEL_NAME)

#     # Ensure vectors are compatible with cosine similarity.
#     embeddings = np.asarray(embeddings, dtype=np.float32)

#     embedding_norms = np.linalg.norm(
#         embeddings, axis=1, keepdims=True
#     )
#     embeddings = embeddings / np.maximum(
#         embedding_norms, 1e-12
#     )

#     methods = ["dense", "sparse", "hybrid_rrf", "hybrid_linear", TITLE_METHOD]

#     all_results = {m: [] for m in methods}
#     retrieval_times = {m: [] for m in methods}

#     title_questions = 0
#     title_questions_found = 0

#     for question_item in questions:
#         question_id = question_item["id"]
#         question = fix_mojibake(question_item["question"])
#         answers = question_item.get("answers", [])

#         # Query actually sent to the retrievers (dash-normalized).
#         query = normalize_query(question)

#         # ------------------------------------------
#         # Dense retrieval
#         # ------------------------------------------

#         start = time.perf_counter()

#         query_embedding = model.encode(
#             query,
#             convert_to_numpy=True,
#             normalize_embeddings=True
#         ).astype(np.float32)

#         dense_scores = embeddings @ query_embedding

#         dense_ranking = np.argsort(
#             dense_scores
#         )[::-1].tolist()

#         retrieval_times["dense"].append(
#             time.perf_counter() - start
#         )

#         # ------------------------------------------
#         # Sparse retrieval: BM25
#         # ------------------------------------------

#         start = time.perf_counter()

#         query_tokens = tokenize_query(query)

#         sparse_scores_valid = bm25.get_scores(query_tokens)

#         sparse_scores = np.full(
#             len(chunks), -np.inf, dtype=np.float32
#         )

#         for corpus_idx, chunk_idx in enumerate(
#             valid_sparse_indices
#         ):
#             sparse_scores[chunk_idx] = (
#                 sparse_scores_valid[corpus_idx]
#             )

#         sparse_ranking = np.argsort(
#             sparse_scores
#         )[::-1].tolist()

#         retrieval_times["sparse"].append(
#             time.perf_counter() - start
#         )

#         # ------------------------------------------
#         # Hybrid retrieval: RRF
#         # ------------------------------------------

#         start = time.perf_counter()

#         rrf_ranking, rrf_scores = (
#             reciprocal_rank_fusion(
#                 dense_ranking,
#                 sparse_ranking
#             )
#         )

#         retrieval_times["hybrid_rrf"].append(
#             time.perf_counter() - start
#         )

#         # ------------------------------------------
#         # Hybrid retrieval: Linear Combination
#         # ------------------------------------------

#         start = time.perf_counter()

#         linear_ranking, linear_scores = (
#             linear_combination_fusion(
#                 dense_scores,
#                 sparse_scores,
#                 alpha=0.5
#             )
#         )

#         retrieval_times["hybrid_linear"].append(
#             time.perf_counter() - start
#         )

#         # ------------------------------------------
#         # Hybrid linear + exact-title lookup
#         # ------------------------------------------

#         start = time.perf_counter()

#         title, forced = forced_title_indices(
#             question, title_index, title_spill, linear_scores
#         )
#         if title:
#             title_questions += 1
#             if forced:
#                 title_questions_found += 1

#         retrieval_times[TITLE_METHOD].append(
#             retrieval_times["hybrid_linear"][-1]
#             + (time.perf_counter() - start)
#         )

#         # ------------------------------------------
#         # Collect top-k results and metrics
#         # ------------------------------------------

#         rankings = {
#             "dense": (dense_ranking, dense_scores, ()),
#             "sparse": (sparse_ranking, sparse_scores, ()),
#             "hybrid_rrf": (rrf_ranking, rrf_scores, ()),
#             "hybrid_linear": (linear_ranking, linear_scores, ()),
#             TITLE_METHOD: (linear_ranking, linear_scores, forced),
#         }

#         for method, (ranking, score_lookup, prefix) in rankings.items():
#             top_indices = apply_document_limit(
#                 ranking, metadata, text_keys,
#                 limit=TOP_K, prefix=prefix
#             )

#             forced_set = set(prefix)
#             retrieved_chunks = []
#             first_answer_rank = None

#             for rank, idx in enumerate(
#                 top_indices, start=1
#             ):
#                 chunk = chunks[idx]
#                 meta = metadata[idx]

#                 text = chunk.get(
#                     "text",
#                     meta.get("text", "")
#                 )

#                 answer_found = contains_answer(
#                     text, answers
#                 )

#                 if (
#                     answer_found
#                     and first_answer_rank is None
#                 ):
#                     first_answer_rank = rank

#                 if isinstance(score_lookup, dict):
#                     score = float(score_lookup.get(idx, 0.0))
#                 else:
#                     score = float(score_lookup[idx])

#                 entry = {
#                     "rank": rank,
#                     "chunk_id": meta.get(
#                         "chunk_id",
#                         chunk.get("chunk_id")
#                     ),
#                     "document_id": meta.get(
#                         "document_id",
#                         chunk.get("document_id")
#                     ),
#                     "title": meta.get(
#                         "title",
#                         chunk.get("title", "")
#                     ),
#                     "url": meta.get(
#                         "url",
#                         chunk.get("url", "")
#                     ),
#                     "score": score,
#                     "answer_string_match": answer_found,
#                     "text": text
#                 }
#                 if method == TITLE_METHOD:
#                     entry["title_match"] = idx in forced_set

#                 retrieved_chunks.append(entry)

#             all_results[method].append({
#                 "id": question_id,
#                 "question": question,
#                 "answers": answers,
#                 "retrieved_chunks": retrieved_chunks,
#                 "answer_hit_at_5": (
#                     first_answer_rank is not None
#                 ),
#                 "first_answer_rank": first_answer_rank,
#                 "reciprocal_rank": (
#                     1.0 / first_answer_rank
#                     if first_answer_rank is not None
#                     else 0.0
#                 )
#             })

#         if int(question_id) % 25 == 0:
#             print(f"Processed question {question_id}")

#     # ----------------------------------------------
#     # Summarize metrics
#     # ----------------------------------------------

#     metrics = {}

#     for method, results in all_results.items():
#         total = len(results)

#         hit_count = sum(
#             result["answer_hit_at_5"]
#             for result in results
#         )

#         mrr = sum(
#             result["reciprocal_rank"]
#             for result in results
#         ) / total if total else 0.0

#         metrics[method] = {
#             "question_count": total,
#             "answer_hit_at_5": (
#                 hit_count / total if total else 0.0
#             ),
#             "answer_hit_count": hit_count,
#             "mrr_at_5": mrr,
#             "average_retrieval_time_ms": (
#                 1000.0
#                 * np.mean(retrieval_times[method])
#             )
#         }

#     # Save individual results.
#     for method, results in all_results.items():
#         output_path = OUTPUT_DIR / f"{method}_results.json"

#         with open(output_path, "w", encoding="utf-8") as f:
#             json.dump(results, f, indent=2, ensure_ascii=False)

#     metrics_path = OUTPUT_DIR / "retrieval_metrics.json"

#     with open(metrics_path, "w", encoding="utf-8") as f:
#         json.dump(metrics, f, indent=2)

#     # Print a compact comparison.
#     print("\n===== RETRIEVAL EVALUATION =====")

#     print(
#         f"{'Method':<20}"
#         f"{'Answer Hit@5':>15}"
#         f"{'MRR@5':>12}"
#         f"{'Time (ms)':>13}"
#     )

#     for method, values in metrics.items():
#         print(
#             f"{method:<20}"
#             f"{values['answer_hit_at_5']:>14.2%}"
#             f"{values['mrr_at_5']:>12.4f}"
#             f"{values['average_retrieval_time_ms']:>13.2f}"
#         )

#     print(
#         f"\nExact-title lookup: {title_questions_found}/{title_questions} "
#         f"CMOA quoted-title questions matched a record"
#     )
#     print(f"Detailed results saved to: {OUTPUT_DIR}")


# if __name__ == "__main__":



#     evaluate()


# import difflib
# import itertools
# import json
# import re
# import time
# import unicodedata
# from pathlib import Path

# import numpy as np
# from rank_bm25 import BM25Okapi
# from sentence_transformers import SentenceTransformer


# # --------------------------------------------------
# # Configuration
# # --------------------------------------------------

# ROOT = Path(__file__).resolve().parent.parent

# QUESTIONS_PATH = ROOT / "data" / "evaluation" / "private_data.json"
# CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
# VECTORS_PATH = ROOT / "data" / "embeddings" / "vectors.npy"
# METADATA_PATH = ROOT / "data" / "embeddings" / "metadata.jsonl"

# OUTPUT_DIR = ROOT / "results"

# MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# TOP_K = 5
# RRF_K = 60
# MAX_CHUNKS_PER_DOCUMENT = 3

# # Exact-title lookup (CMOA artwork questions)
# TITLE_METHOD = "hybrid_linear_title"
# TITLE_DOC_PREFIX = "cmoa_collection"   # document_ids that hold artwork records
# MAX_FORCED_TITLE_CHUNKS = 3
# SPILL_CHARS = 160   # if a Title line is this close to a chunk's end, also pull the next chunk


# # --------------------------------------------------
# # File loading
# # --------------------------------------------------

# def load_jsonl(path):
#     with open(path, "r", encoding="utf-8") as f:
#         return [json.loads(line) for line in f if line.strip()]


# def load_questions(path):
#     with open(path, "r", encoding="utf-8") as f:
#         return json.load(f)


# def load_data():
#     questions = load_questions(QUESTIONS_PATH)
#     chunks = load_jsonl(CHUNKS_PATH)
#     metadata = load_jsonl(METADATA_PATH)
#     embeddings = np.load(VECTORS_PATH)

#     if len(chunks) != len(metadata):
#         raise ValueError(
#             f"Chunk/metadata count mismatch: "
#             f"{len(chunks)} vs {len(metadata)}"
#         )

#     if len(chunks) != len(embeddings):
#         raise ValueError(
#             f"Chunk/embedding count mismatch: "
#             f"{len(chunks)} vs {len(embeddings)}"
#         )

#     # Confirm that metadata and embeddings refer to the same chunks.
#     for i, (chunk, meta) in enumerate(zip(chunks, metadata)):
#         if (
#             chunk.get("chunk_id") is not None
#             and meta.get("chunk_id") is not None
#             and chunk["chunk_id"] != meta["chunk_id"]
#         ):
#             raise ValueError(
#                 f"Chunk order mismatch at index {i}: "
#                 f"{chunk['chunk_id']} vs {meta['chunk_id']}"
#             )

#     print(f"Loaded {len(questions)} questions")
#     print(f"Loaded {len(chunks)} chunks")
#     print(f"Embedding shape: {embeddings.shape}")

#     return questions, chunks, metadata, embeddings


# # --------------------------------------------------
# # Text processing and answer matching
# # --------------------------------------------------

# # En/em dashes -> hyphen (corpus writes seasons as "2026-27"),
# # curly quotes/apostrophes -> straight.
# _CHAR_MAP = str.maketrans({
#     "\u2013": "-", "\u2014": "-", "\u2212": "-",
#     "\u2018": "'", "\u2019": "'",
#     "\u201c": '"', "\u201d": '"', "\u201e": '"',
# })
# _DASH_MAP = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2212": "-"})
# _MOJIBAKE_RE = re.compile("\u00e2\u20ac|\u00c3|\u00c2")


# def fix_mojibake(text):
#     """Undo UTF-8-read-as-cp1252 garbling (e.g. 'â€œ' -> '“'). No-op on clean text."""
#     if not isinstance(text, str):
#         return text
#     for _ in range(2):
#         if not _MOJIBAKE_RE.search(text):
#             break
#         try:
#             raw = bytearray()
#             for ch in text:
#                 try:
#                     raw += ch.encode("cp1252")
#                 except UnicodeEncodeError:
#                     raw += ch.encode("latin-1")
#             fixed = bytes(raw).decode("utf-8")
#         except (UnicodeEncodeError, UnicodeDecodeError):
#             break
#         if fixed == text:
#             break
#         text = fixed
#     return text


# def normalize_query(text):
#     """Query-side cleanup used for BOTH the dense and sparse query."""
#     return fix_mojibake(text).translate(_DASH_MAP)


# def tokenize(text):
#     # Used for both the corpus and the query, so punctuation variants
#     # (en dash vs hyphen, curly vs straight apostrophe) always agree.
#     # Possessives are stripped ("Pittsburgh's" -> "pittsburgh") so that a
#     # possessive token never acts as a rare, highly weighted BM25 term
#     # (it otherwise pulls in headline-list chunks full of "X's").
#     text = text.translate(_CHAR_MAP).lower()
#     text = re.sub(r"(?<=\w)'s\b", "", text)
#     return re.findall(r"\b[\w]+(?:['-][\w]+)*\b", text)


# _MONTH_SHORT_ALIASES = {
#     "january": ["jan"],
#     "february": ["feb"],
#     "march": ["mar"],
#     "april": ["apr"],
#     "may": [],
#     "june": ["jun"],
#     "july": ["jul"],
#     "august": ["aug"],
#     "september": ["sep", "sept"],
#     "october": ["oct"],
#     "november": ["nov"],
#     "december": ["dec"],
# }


# def tokenize_query(text):
#     tokens = tokenize(text)
#     extra = []
#     for t in tokens:
#         if t in _MONTH_SHORT_ALIASES:
#             extra.extend(_MONTH_SHORT_ALIASES[t])
#     return tokens + extra


# def normalize_text(text):
#     text = unicodedata.normalize("NFKD", str(text))
#     text = "".join(
#         char for char in text
#         if not unicodedata.combining(char)
#     )
#     text = text.lower()
#     text = re.sub(r"[^\w]+", " ", text)
#     return re.sub(r"\s+", " ", text).strip()


# def norm_key(text):
#     """Casefold, straighten quotes/dashes, collapse whitespace (for title matching)."""
#     text = str(text).translate(_CHAR_MAP).casefold()
#     return re.sub(r"\s+", " ", text).strip()


# def text_key(text):
#     """Cheap identity key for detecting duplicate chunk text."""
#     return hash(re.sub(r"\s+", " ", text).strip().lower())


# def contains_answer(text, answers):
#     """
#     Approximate answer matching.

#     Checks whether at least one reference answer occurs in
#     the retrieved chunk. This does not detect paraphrases.
#     """
#     normalized_text = normalize_text(text)

#     for answer in answers:
#         normalized_answer = normalize_text(answer)

#         if not normalized_answer:
#             continue

#         # Match whole normalized phrases rather than arbitrary
#         # substrings. For example, "1" should not match "1981".
#         pattern = (
#             r"(?<!\w)"
#             + re.escape(normalized_answer)
#             + r"(?!\w)"
#         )

#         if re.search(pattern, normalized_text):
#             return True

#     return False


# # --------------------------------------------------
# # Exact-title lookup for CMOA artwork questions
# # --------------------------------------------------

# _TITLE_LINE_RE = re.compile(r"^Title:\s*(.+?)\s*$", re.MULTILINE)


# def build_title_index(chunks, metadata):
#     """
#     Map normalized artwork title -> chunk indices whose text contains a
#     'Title: <title>' line. Also records a 'spill' chunk when the Title line
#     sits at the very end of a chunk (the record continues in the next one).
#     """
#     index = {}
#     spill = {}

#     for i, (chunk, meta) in enumerate(zip(chunks, metadata)):
#         doc_id = str(meta.get("document_id", chunk.get("document_id", "")))
#         if not doc_id.startswith(TITLE_DOC_PREFIX):
#             continue

#         text = chunk.get("text", meta.get("text", ""))

#         for match in _TITLE_LINE_RE.finditer(text):
#             key = norm_key(match.group(1))
#             bucket = index.setdefault(key, [])
#             if i not in bucket:
#                 bucket.append(i)

#             near_end = len(text) - match.start() < SPILL_CHARS
#             if near_end and i + 1 < len(chunks):
#                 next_doc = str(
#                     metadata[i + 1].get(
#                         "document_id", chunks[i + 1].get("document_id", "")
#                     )
#                 )
#                 if next_doc == doc_id:
#                     spill[i] = i + 1

#     return index, spill


# def extract_quoted_title(question):
#     """Text between the first and last double quote, or None."""
#     q = question.translate(_CHAR_MAP)
#     first, last = q.find('"'), q.rfind('"')
#     if first == -1 or last <= first:
#         return None
#     return q[first + 1:last].strip() or None


# def forced_title_indices(question, title_index, spill, score_lookup):
#     """
#     For a 'Carnegie Museum of Art ... "<title>"' question, return
#     (title, chunk indices that contain that exact title), best-scoring first.
#     Returns (None, []) when the question is not of that form.
#     """
#     if "carnegie museum of art" not in norm_key(question):
#         return None, []

#     title = extract_quoted_title(question)
#     if not title:
#         return None, []

#     matches = title_index.get(norm_key(title), [])
#     matches = sorted(matches, key=lambda i: score_lookup[i], reverse=True)

#     forced = []
#     for i in matches:
#         for j in (i, spill.get(i)):
#             if j is not None and j not in forced:
#                 forced.append(j)

#     return title, forced[:MAX_FORCED_TITLE_CHUNKS]


# # --------------------------------------------------
# # Ranking utilities
# # --------------------------------------------------

# def apply_document_limit(
#     ranked_indices,
#     metadata,
#     text_keys,
#     limit=TOP_K,
#     prefix=()
# ):
#     """
#     Keep the ranking order while
#       * putting any `prefix` indices first,
#       * allowing at most MAX_CHUNKS_PER_DOCUMENT chunks per document,
#       * skipping chunks whose text is identical to one already kept
#         (the corpus contains duplicate copies of some documents),
#       * stopping once `limit` chunks are collected.
#     """
#     results = []
#     document_counts = {}
#     seen_indices = set()
#     seen_texts = set()

#     for idx in itertools.chain(prefix, ranked_indices):
#         idx = int(idx)

#         if idx in seen_indices:
#             continue
#         seen_indices.add(idx)

#         if text_keys[idx] in seen_texts:
#             continue

#         document_id = metadata[idx].get(
#             "document_id",
#             metadata[idx].get("chunk_id", str(idx))
#         )

#         count = document_counts.get(document_id, 0)

#         if count >= MAX_CHUNKS_PER_DOCUMENT:
#             continue

#         results.append(idx)
#         seen_texts.add(text_keys[idx])
#         document_counts[document_id] = count + 1

#         if len(results) >= limit:
#             break

#     return results


# def linear_combination_fusion(
#     dense_scores,
#     sparse_scores,
#     alpha=0.5
# ):
#     """
#     Linear Combination Fusion:
#     Normalizes dense and sparse scores to [0, 1] using min-max scaling,
#     then computes: score(d) = alpha * norm_dense(d) + (1 - alpha) * norm_sparse(d)
#     """
#     d_min, d_max = np.min(dense_scores), np.max(dense_scores)
#     dense_norm = (dense_scores - d_min) / (d_max - d_min + 1e-9)

#     # Filter out -inf or non-finite sparse scores
#     s_finite = np.where(np.isneginf(sparse_scores), 0.0, sparse_scores)
#     s_min, s_max = np.min(s_finite), np.max(s_finite)
#     sparse_norm = (s_finite - s_min) / (s_max - s_min + 1e-9)

#     fused_scores = alpha * dense_norm + (1.0 - alpha) * sparse_norm
#     ranking = np.argsort(fused_scores)[::-1].tolist()
#     score_dict = {idx: float(fused_scores[idx]) for idx in range(len(fused_scores))}
#     return ranking, score_dict


# def reciprocal_rank_fusion(
#     dense_ranking,
#     sparse_ranking,
#     rrf_k=RRF_K
# ):
#     """
#     Reciprocal Rank Fusion:
#     score(d) = sum(1 / (rrf_k + rank(d)))
#     """
#     scores = {}

#     for rank, idx in enumerate(dense_ranking, start=1):
#         scores[idx] = scores.get(idx, 0.0) + (
#             1.0 / (rrf_k + rank)
#         )

#     for rank, idx in enumerate(sparse_ranking, start=1):
#         scores[idx] = scores.get(idx, 0.0) + (
#             1.0 / (rrf_k + rank)
#         )

#     return sorted(
#         scores,
#         key=lambda idx: scores[idx],
#         reverse=True
#     ), scores


# # --------------------------------------------------
# # Evaluation
# # --------------------------------------------------

# def evaluate():
#     questions, chunks, metadata, embeddings = load_data()

#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#     # Build BM25 index.
#     tokenized_chunks = [
#         tokenize(chunk.get("text", ""))
#         for chunk in chunks
#     ]

#     valid_sparse_indices = [
#         i for i, tokens in enumerate(tokenized_chunks)
#         if tokens
#     ]

#     bm25_corpus = [
#         tokenized_chunks[i]
#         for i in valid_sparse_indices
#     ]

#     bm25 = BM25Okapi(bm25_corpus)

#     # Duplicate-text keys and exact-title index.
#     text_keys = [
#         text_key(chunk.get("text", meta.get("text", "")))
#         for chunk, meta in zip(chunks, metadata)
#     ]
#     title_index, title_spill = build_title_index(chunks, metadata)
#     print(f"Title index: {len(title_index)} distinct artwork titles")

#     # Load the embedding model once.
#     model = SentenceTransformer(MODEL_NAME)

#     # Ensure vectors are compatible with cosine similarity.
#     embeddings = np.asarray(embeddings, dtype=np.float32)

#     embedding_norms = np.linalg.norm(
#         embeddings, axis=1, keepdims=True
#     )
#     embeddings = embeddings / np.maximum(
#         embedding_norms, 1e-12
#     )

#     methods = ["dense", "sparse", "hybrid_rrf", "hybrid_linear", TITLE_METHOD]

#     all_results = {m: [] for m in methods}
#     retrieval_times = {m: [] for m in methods}

#     title_questions = 0
#     title_questions_found = 0
#     unmatched_titles = []

#     for question_item in questions:
#         question_id = question_item["id"]
#         question = fix_mojibake(question_item["question"])
#         answers = question_item.get("answers", [])

#         # Query actually sent to the retrievers (dash-normalized).
#         query = normalize_query(question)

#         # ------------------------------------------
#         # Dense retrieval
#         # ------------------------------------------

#         start = time.perf_counter()

#         query_embedding = model.encode(
#             query,
#             convert_to_numpy=True,
#             normalize_embeddings=True
#         ).astype(np.float32)

#         dense_scores = embeddings @ query_embedding

#         dense_ranking = np.argsort(
#             dense_scores
#         )[::-1].tolist()

#         retrieval_times["dense"].append(
#             time.perf_counter() - start
#         )

#         # ------------------------------------------
#         # Sparse retrieval: BM25
#         # ------------------------------------------

#         start = time.perf_counter()

#         query_tokens = tokenize_query(query)

#         sparse_scores_valid = bm25.get_scores(query_tokens)

#         sparse_scores = np.full(
#             len(chunks), -np.inf, dtype=np.float32
#         )

#         for corpus_idx, chunk_idx in enumerate(
#             valid_sparse_indices
#         ):
#             sparse_scores[chunk_idx] = (
#                 sparse_scores_valid[corpus_idx]
#             )

#         sparse_ranking = np.argsort(
#             sparse_scores
#         )[::-1].tolist()

#         retrieval_times["sparse"].append(
#             time.perf_counter() - start
#         )

#         # ------------------------------------------
#         # Hybrid retrieval: RRF
#         # ------------------------------------------

#         start = time.perf_counter()

#         rrf_ranking, rrf_scores = (
#             reciprocal_rank_fusion(
#                 dense_ranking,
#                 sparse_ranking
#             )
#         )

#         retrieval_times["hybrid_rrf"].append(
#             time.perf_counter() - start
#         )

#         # ------------------------------------------
#         # Hybrid retrieval: Linear Combination
#         # ------------------------------------------

#         start = time.perf_counter()

#         linear_ranking, linear_scores = (
#             linear_combination_fusion(
#                 dense_scores,
#                 sparse_scores,
#                 alpha=0.5
#             )
#         )

#         retrieval_times["hybrid_linear"].append(
#             time.perf_counter() - start
#         )

#         # ------------------------------------------
#         # Hybrid linear + exact-title lookup
#         # ------------------------------------------

#         start = time.perf_counter()

#         title, forced = forced_title_indices(
#             question, title_index, title_spill, linear_scores
#         )
#         if title:
#             title_questions += 1
#             if forced:
#                 title_questions_found += 1
#             else:
#                 unmatched_titles.append((
#                     question_id,
#                     title,
#                     difflib.get_close_matches(
#                         norm_key(title), list(title_index), n=3, cutoff=0.6
#                     ),
#                 ))

#         retrieval_times[TITLE_METHOD].append(
#             retrieval_times["hybrid_linear"][-1]
#             + (time.perf_counter() - start)
#         )

#         # ------------------------------------------
#         # Collect top-k results and metrics
#         # ------------------------------------------

#         rankings = {
#             "dense": (dense_ranking, dense_scores, ()),
#             "sparse": (sparse_ranking, sparse_scores, ()),
#             "hybrid_rrf": (rrf_ranking, rrf_scores, ()),
#             "hybrid_linear": (linear_ranking, linear_scores, ()),
#             TITLE_METHOD: (linear_ranking, linear_scores, forced),
#         }

#         for method, (ranking, score_lookup, prefix) in rankings.items():
#             top_indices = apply_document_limit(
#                 ranking, metadata, text_keys,
#                 limit=TOP_K, prefix=prefix
#             )

#             forced_set = set(prefix)
#             retrieved_chunks = []
#             first_answer_rank = None

#             for rank, idx in enumerate(
#                 top_indices, start=1
#             ):
#                 chunk = chunks[idx]
#                 meta = metadata[idx]

#                 text = chunk.get(
#                     "text",
#                     meta.get("text", "")
#                 )

#                 answer_found = contains_answer(
#                     text, answers
#                 )

#                 if (
#                     answer_found
#                     and first_answer_rank is None
#                 ):
#                     first_answer_rank = rank

#                 if isinstance(score_lookup, dict):
#                     score = float(score_lookup.get(idx, 0.0))
#                 else:
#                     score = float(score_lookup[idx])

#                 entry = {
#                     "rank": rank,
#                     "chunk_id": meta.get(
#                         "chunk_id",
#                         chunk.get("chunk_id")
#                     ),
#                     "document_id": meta.get(
#                         "document_id",
#                         chunk.get("document_id")
#                     ),
#                     "title": meta.get(
#                         "title",
#                         chunk.get("title", "")
#                     ),
#                     "url": meta.get(
#                         "url",
#                         chunk.get("url", "")
#                     ),
#                     "score": score,
#                     "answer_string_match": answer_found,
#                     "text": text
#                 }
#                 if method == TITLE_METHOD:
#                     entry["title_match"] = idx in forced_set

#                 retrieved_chunks.append(entry)

#             all_results[method].append({
#                 "id": question_id,
#                 "question": question,
#                 "answers": answers,
#                 "retrieved_chunks": retrieved_chunks,
#                 "answer_hit_at_5": (
#                     first_answer_rank is not None
#                 ),
#                 "first_answer_rank": first_answer_rank,
#                 "reciprocal_rank": (
#                     1.0 / first_answer_rank
#                     if first_answer_rank is not None
#                     else 0.0
#                 )
#             })

#         if int(question_id) % 25 == 0:
#             print(f"Processed question {question_id}")

#     # ----------------------------------------------
#     # Summarize metrics
#     # ----------------------------------------------

#     metrics = {}

#     for method, results in all_results.items():
#         total = len(results)

#         hit_count = sum(
#             result["answer_hit_at_5"]
#             for result in results
#         )

#         mrr = sum(
#             result["reciprocal_rank"]
#             for result in results
#         ) / total if total else 0.0

#         metrics[method] = {
#             "question_count": total,
#             "answer_hit_at_5": (
#                 hit_count / total if total else 0.0
#             ),
#             "answer_hit_count": hit_count,
#             "mrr_at_5": mrr,
#             "average_retrieval_time_ms": (
#                 1000.0
#                 * np.mean(retrieval_times[method])
#             )
#         }

#     # Save individual results.
#     for method, results in all_results.items():
#         output_path = OUTPUT_DIR / f"{method}_results.json"

#         with open(output_path, "w", encoding="utf-8") as f:
#             json.dump(results, f, indent=2, ensure_ascii=False)

#     metrics_path = OUTPUT_DIR / "retrieval_metrics.json"

#     with open(metrics_path, "w", encoding="utf-8") as f:
#         json.dump(metrics, f, indent=2)

#     # Print a compact comparison.
#     print("\n===== RETRIEVAL EVALUATION =====")

#     print(
#         f"{'Method':<20}"
#         f"{'Answer Hit@5':>15}"
#         f"{'MRR@5':>12}"
#         f"{'Time (ms)':>13}"
#     )

#     for method, values in metrics.items():
#         print(
#             f"{method:<20}"
#             f"{values['answer_hit_at_5']:>14.2%}"
#             f"{values['mrr_at_5']:>12.4f}"
#             f"{values['average_retrieval_time_ms']:>13.2f}"
#         )

#     print(
#         f"\nExact-title lookup: {title_questions_found}/{title_questions} "
#         f"CMOA quoted-title questions matched a record"
#     )
#     for qid, title, close in unmatched_titles:
#         print(f"  no exact title for Q{qid}: {title!r}; closest index titles: {close}")
#     print(f"Detailed results saved to: {OUTPUT_DIR}")


# if __name__ == "__main__":
#     evaluate()


import argparse
import difflib
import itertools
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

QUESTIONS_PATH = ROOT / "data" / "evaluation" / "private_data.json"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
VECTORS_PATH = ROOT / "data" / "embeddings" / "vectors.npy"
METADATA_PATH = ROOT / "data" / "embeddings" / "metadata.jsonl"

OUTPUT_DIR = ROOT / "results"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
RRF_K = 60
MAX_CHUNKS_PER_DOCUMENT = 3

# Exact-title lookup (CMOA artwork questions)
TITLE_METHOD = "hybrid_linear_title"
TITLE_DOC_PREFIX = "cmoa_collection"   # document_ids that hold artwork records
MAX_FORCED_TITLE_CHUNKS = 3
SPILL_CHARS = 160   # if a Title line is this close to a chunk's end, also pull the next chunk


# --------------------------------------------------
# File loading
# --------------------------------------------------

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data():
    questions = load_questions(QUESTIONS_PATH)
    chunks = load_jsonl(CHUNKS_PATH)
    metadata = load_jsonl(METADATA_PATH)
    embeddings = np.load(VECTORS_PATH)

    if len(chunks) != len(metadata):
        raise ValueError(
            f"Chunk/metadata count mismatch: "
            f"{len(chunks)} vs {len(metadata)}"
        )

    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk/embedding count mismatch: "
            f"{len(chunks)} vs {len(embeddings)}"
        )

    # Confirm that metadata and embeddings refer to the same chunks.
    for i, (chunk, meta) in enumerate(zip(chunks, metadata)):
        if (
            chunk.get("chunk_id") is not None
            and meta.get("chunk_id") is not None
            and chunk["chunk_id"] != meta["chunk_id"]
        ):
            raise ValueError(
                f"Chunk order mismatch at index {i}: "
                f"{chunk['chunk_id']} vs {meta['chunk_id']}"
            )

    print(f"Loaded {len(questions)} questions")
    print(f"Loaded {len(chunks)} chunks")
    print(f"Embedding shape: {embeddings.shape}")

    return questions, chunks, metadata, embeddings


# --------------------------------------------------
# Text processing and answer matching
# --------------------------------------------------

# En/em dashes -> hyphen (corpus writes seasons as "2026-27"),
# curly quotes/apostrophes -> straight.
_CHAR_MAP = str.maketrans({
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
})
_DASH_MAP = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2212": "-"})
_MOJIBAKE_RE = re.compile("\u00e2\u20ac|\u00c3|\u00c2")


def fix_mojibake(text):
    """Undo UTF-8-read-as-cp1252 garbling (e.g. 'â€œ' -> '“'). No-op on clean text."""
    if not isinstance(text, str):
        return text
    for _ in range(2):
        if not _MOJIBAKE_RE.search(text):
            break
        try:
            raw = bytearray()
            for ch in text:
                try:
                    raw += ch.encode("cp1252")
                except UnicodeEncodeError:
                    raw += ch.encode("latin-1")
            fixed = bytes(raw).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if fixed == text:
            break
        text = fixed
    return text


def normalize_query(text):
    """Query-side cleanup used for BOTH the dense and sparse query."""
    return fix_mojibake(text).translate(_DASH_MAP)


def tokenize(text):
    # Used for both the corpus and the query, so punctuation variants
    # (en dash vs hyphen, curly vs straight apostrophe) always agree.
    # Possessives are stripped ("Pittsburgh's" -> "pittsburgh") so that a
    # possessive token never acts as a rare, highly weighted BM25 term
    # (it otherwise pulls in headline-list chunks full of "X's").
    text = text.translate(_CHAR_MAP).lower()
    text = re.sub(r"(?<=\w)'s\b", "", text)
    return re.findall(r"\b[\w]+(?:['-][\w]+)*\b", text)


_MONTH_SHORT_ALIASES = {
    "january": ["jan"],
    "february": ["feb"],
    "march": ["mar"],
    "april": ["apr"],
    "may": [],
    "june": ["jun"],
    "july": ["jul"],
    "august": ["aug"],
    "september": ["sep", "sept"],
    "october": ["oct"],
    "november": ["nov"],
    "december": ["dec"],
}


def tokenize_query(text):
    tokens = tokenize(text)
    extra = []
    for t in tokens:
        if t in _MONTH_SHORT_ALIASES:
            extra.extend(_MONTH_SHORT_ALIASES[t])
    return tokens + extra


def normalize_text(text):
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )
    text = text.lower()
    text = re.sub(r"[^\w]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_key(text):
    """Casefold, straighten quotes/dashes, collapse whitespace (for title matching)."""
    text = str(text).translate(_CHAR_MAP).casefold()
    return re.sub(r"\s+", " ", text).strip()


def text_key(text):
    """Cheap identity key for detecting duplicate chunk text."""
    return hash(re.sub(r"\s+", " ", text).strip().lower())


def contains_answer(text, answers):
    """
    Approximate answer matching.

    Checks whether at least one reference answer occurs in
    the retrieved chunk. This does not detect paraphrases.
    """
    normalized_text = normalize_text(text)

    for answer in answers:
        normalized_answer = normalize_text(answer)

        if not normalized_answer:
            continue

        # Match whole normalized phrases rather than arbitrary
        # substrings. For example, "1" should not match "1981".
        pattern = (
            r"(?<!\w)"
            + re.escape(normalized_answer)
            + r"(?!\w)"
        )

        if re.search(pattern, normalized_text):
            return True

    return False


# --------------------------------------------------
# Exact-title lookup for CMOA artwork questions
# --------------------------------------------------

_TITLE_LINE_RE = re.compile(r"^Title:\s*(.+?)\s*$", re.MULTILINE)


def build_title_index(chunks, metadata):
    """
    Map normalized artwork title -> chunk indices whose text contains a
    'Title: <title>' line. Also records a 'spill' chunk when the Title line
    sits at the very end of a chunk (the record continues in the next one).
    """
    index = {}
    spill = {}

    for i, (chunk, meta) in enumerate(zip(chunks, metadata)):
        doc_id = str(meta.get("document_id", chunk.get("document_id", "")))
        if not doc_id.startswith(TITLE_DOC_PREFIX):
            continue

        text = chunk.get("text", meta.get("text", ""))

        for match in _TITLE_LINE_RE.finditer(text):
            key = norm_key(match.group(1))
            bucket = index.setdefault(key, [])
            if i not in bucket:
                bucket.append(i)

            near_end = len(text) - match.start() < SPILL_CHARS
            if near_end and i + 1 < len(chunks):
                next_doc = str(
                    metadata[i + 1].get(
                        "document_id", chunks[i + 1].get("document_id", "")
                    )
                )
                if next_doc == doc_id:
                    spill[i] = i + 1

    return index, spill


def extract_quoted_title(question):
    """Text between the first and last double quote, or None."""
    q = question.translate(_CHAR_MAP)
    first, last = q.find('"'), q.rfind('"')
    if first == -1 or last <= first:
        return None
    return q[first + 1:last].strip() or None


def forced_title_indices(question, title_index, spill, score_lookup):
    """
    For a 'Carnegie Museum of Art ... "<title>"' question, return
    (title, chunk indices that contain that exact title), best-scoring first.
    Returns (None, []) when the question is not of that form.
    """
    if "carnegie museum of art" not in norm_key(question):
        return None, []

    title = extract_quoted_title(question)
    if not title:
        return None, []

    matches = title_index.get(norm_key(title), [])
    matches = sorted(matches, key=lambda i: score_lookup[i], reverse=True)

    forced = []
    for i in matches:
        for j in (i, spill.get(i)):
            if j is not None and j not in forced:
                forced.append(j)

    return title, forced[:MAX_FORCED_TITLE_CHUNKS]


# --------------------------------------------------
# Ranking utilities
# --------------------------------------------------

def apply_document_limit(
    ranked_indices,
    metadata,
    text_keys,
    limit=TOP_K,
    prefix=()
):
    """
    Keep the ranking order while
      * putting any `prefix` indices first,
      * allowing at most MAX_CHUNKS_PER_DOCUMENT chunks per document,
      * skipping chunks whose text is identical to one already kept
        (the corpus contains duplicate copies of some documents),
      * stopping once `limit` chunks are collected.
    """
    results = []
    document_counts = {}
    seen_indices = set()
    seen_texts = set()

    for idx in itertools.chain(prefix, ranked_indices):
        idx = int(idx)

        if idx in seen_indices:
            continue
        seen_indices.add(idx)

        if text_keys[idx] in seen_texts:
            continue

        document_id = metadata[idx].get(
            "document_id",
            metadata[idx].get("chunk_id", str(idx))
        )

        count = document_counts.get(document_id, 0)

        if count >= MAX_CHUNKS_PER_DOCUMENT:
            continue

        results.append(idx)
        seen_texts.add(text_keys[idx])
        document_counts[document_id] = count + 1

        if len(results) >= limit:
            break

    return results


def linear_combination_fusion(
    dense_scores,
    sparse_scores,
    alpha=0.2
):
    """
    Linear Combination Fusion:
    Normalizes dense and sparse scores to [0, 1] using min-max scaling,
    then computes: score(d) = alpha * norm_dense(d) + (1 - alpha) * norm_sparse(d)
    """
    d_min, d_max = np.min(dense_scores), np.max(dense_scores)
    dense_norm = (dense_scores - d_min) / (d_max - d_min + 1e-9)

    # Filter out -inf or non-finite sparse scores
    s_finite = np.where(np.isneginf(sparse_scores), 0.0, sparse_scores)
    s_min, s_max = np.min(s_finite), np.max(s_finite)
    sparse_norm = (s_finite - s_min) / (s_max - s_min + 1e-9)

    fused_scores = alpha * dense_norm + (1.0 - alpha) * sparse_norm
    ranking = np.argsort(fused_scores)[::-1].tolist()
    score_dict = {idx: float(fused_scores[idx]) for idx in range(len(fused_scores))}
    return ranking, score_dict


def reciprocal_rank_fusion(
    dense_ranking,
    sparse_ranking,
    rrf_k=RRF_K
):
    """
    Reciprocal Rank Fusion:
    score(d) = sum(1 / (rrf_k + rank))
    """
    scores = {}

    for rank, idx in enumerate(dense_ranking, start=1):
        scores[idx] = scores.get(idx, 0.0) + (
            1.0 / (rrf_k + rank)
        )

    for rank, idx in enumerate(sparse_ranking, start=1):
        scores[idx] = scores.get(idx, 0.0) + (
            1.0 / (rrf_k + rank)
        )

    return sorted(
        scores,
        key=lambda idx: scores[idx],
        reverse=True
    ), scores


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate():
    questions, chunks, metadata, embeddings = load_data()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build BM25 index.
    tokenized_chunks = [
        tokenize(chunk.get("text", ""))
        for chunk in chunks
    ]

    valid_sparse_indices = [
        i for i, tokens in enumerate(tokenized_chunks)
        if tokens
    ]

    bm25_corpus = [
        tokenized_chunks[i]
        for i in valid_sparse_indices
    ]

    bm25 = BM25Okapi(bm25_corpus)

    # Duplicate-text keys and exact-title index.
    text_keys = [
        text_key(chunk.get("text", meta.get("text", "")))
        for chunk, meta in zip(chunks, metadata)
    ]
    title_index, title_spill = build_title_index(chunks, metadata)
    print(f"Title index: {len(title_index)} distinct artwork titles")

    # Load the embedding model once.
    model = SentenceTransformer(MODEL_NAME)

    # Ensure vectors are compatible with cosine similarity.
    embeddings = np.asarray(embeddings, dtype=np.float32)

    embedding_norms = np.linalg.norm(
        embeddings, axis=1, keepdims=True
    )
    embeddings = embeddings / np.maximum(
        embedding_norms, 1e-12
    )

    SPARSE_TITLE_METHOD = "sparse_title"

    methods = [
        "dense",
        "sparse",
        "hybrid_rrf",
        "hybrid_linear",
        TITLE_METHOD,
        SPARSE_TITLE_METHOD,
    ]

    all_results = {m: [] for m in methods}
    retrieval_times = {m: [] for m in methods}

    title_questions = 0
    title_questions_found = 0
    unmatched_titles = []

    for question_item in questions:
        question_id = question_item["id"]
        question = fix_mojibake(question_item["question"])
        answers = question_item.get("answers", [])

        # Query actually sent to the retrievers (dash-normalized).
        query = normalize_query(question)

        # ------------------------------------------
        # Dense retrieval
        # ------------------------------------------

        start = time.perf_counter()

        query_embedding = model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype(np.float32)

        dense_scores = embeddings @ query_embedding

        dense_ranking = np.argsort(
            dense_scores
        )[::-1].tolist()

        retrieval_times["dense"].append(
            time.perf_counter() - start
        )

        # ------------------------------------------
        # Sparse retrieval: BM25
        # ------------------------------------------

        start = time.perf_counter()

        query_tokens = tokenize_query(query)

        sparse_scores_valid = bm25.get_scores(query_tokens)

        sparse_scores = np.full(
            len(chunks), -np.inf, dtype=np.float32
        )

        for corpus_idx, chunk_idx in enumerate(
            valid_sparse_indices
        ):
            sparse_scores[chunk_idx] = (
                sparse_scores_valid[corpus_idx]
            )

        sparse_ranking = np.argsort(
            sparse_scores
        )[::-1].tolist()

        retrieval_times["sparse"].append(
            time.perf_counter() - start
        )

        # ------------------------------------------
        # Hybrid retrieval: RRF
        # ------------------------------------------

        start = time.perf_counter()

        rrf_ranking, rrf_scores = (
            reciprocal_rank_fusion(
                dense_ranking,
                sparse_ranking
            )
        )

        retrieval_times["hybrid_rrf"].append(
            time.perf_counter() - start
        )

        # ------------------------------------------
        # Hybrid retrieval: Linear Combination
        # ------------------------------------------

        start = time.perf_counter()

        linear_ranking, linear_scores = (
            linear_combination_fusion(
                dense_scores,
                sparse_scores,
                alpha=0.5
            )
        )

        retrieval_times["hybrid_linear"].append(
            time.perf_counter() - start
        )

        # ------------------------------------------
        # Hybrid linear + exact-title lookup
        # ------------------------------------------

        start = time.perf_counter()

        title, forced = forced_title_indices(
            question, title_index, title_spill, linear_scores
        )
        if title:
            title_questions += 1
            if forced:
                title_questions_found += 1
            else:
                unmatched_titles.append((
                    question_id,
                    title,
                    difflib.get_close_matches(
                        norm_key(title), list(title_index), n=3, cutoff=0.6
                    ),
                ))

        retrieval_times[TITLE_METHOD].append(
            retrieval_times["hybrid_linear"][-1]
            + (time.perf_counter() - start)
        )

        # ------------------------------------------
        # Sparse + exact-title lookup
        # ------------------------------------------

        start = time.perf_counter()

        sparse_title, sparse_forced = forced_title_indices(
            question,
            title_index,
            title_spill,
            {
                idx: float(score)
                for idx, score in enumerate(sparse_scores)
            },
        )

        retrieval_times[SPARSE_TITLE_METHOD].append(
            time.perf_counter() - start
        )

        # ------------------------------------------
        # Collect top-k results and metrics
        # ------------------------------------------

        rankings = {
            "dense": (dense_ranking, dense_scores, ()),
            "sparse": (sparse_ranking, sparse_scores, ()),
            "hybrid_rrf": (rrf_ranking, rrf_scores, ()),
            "hybrid_linear": (linear_ranking, linear_scores, ()),
            TITLE_METHOD: (linear_ranking, linear_scores, forced),
            SPARSE_TITLE_METHOD: (
                sparse_ranking,
                sparse_scores,
                sparse_forced,
            ),
        }

        for method, (ranking, score_lookup, prefix) in rankings.items():
            top_indices = apply_document_limit(
                ranking, metadata, text_keys,
                limit=TOP_K, prefix=prefix
            )

            forced_set = set(prefix)
            retrieved_chunks = []
            first_answer_rank = None

            for rank, idx in enumerate(
                top_indices, start=1
            ):
                chunk = chunks[idx]
                meta = metadata[idx]

                text = chunk.get(
                    "text",
                    meta.get("text", "")
                )

                answer_found = contains_answer(
                    text, answers
                )

                if (
                    answer_found
                    and first_answer_rank is None
                ):
                    first_answer_rank = rank

                if isinstance(score_lookup, dict):
                    score = float(score_lookup.get(idx, 0.0))
                else:
                    score = float(score_lookup[idx])

                entry = {
                    "rank": rank,
                    "chunk_id": meta.get(
                        "chunk_id",
                        chunk.get("chunk_id")
                    ),
                    "document_id": meta.get(
                        "document_id",
                        chunk.get("document_id")
                    ),
                    "title": meta.get(
                        "title",
                        chunk.get("title", "")
                    ),
                    "url": meta.get(
                        "url",
                        chunk.get("url", "")
                    ),
                    "score": score,
                    "answer_string_match": answer_found,
                    "text": text
                }
                if method in (TITLE_METHOD, SPARSE_TITLE_METHOD):
                    entry["title_match"] = idx in forced_set

                retrieved_chunks.append(entry)

            all_results[method].append({
                "id": question_id,
                "question": question,
                "answers": answers,
                "retrieved_chunks": retrieved_chunks,
                "answer_hit_at_5": (
                    first_answer_rank is not None
                ),
                "first_answer_rank": first_answer_rank,
                "reciprocal_rank": (
                    1.0 / first_answer_rank
                    if first_answer_rank is not None
                    else 0.0
                )
            })

        if int(question_id) % 25 == 0:
            print(f"Processed question {question_id}")

    # ----------------------------------------------
    # Summarize metrics
    # ----------------------------------------------

    metrics = {}

    for method, results in all_results.items():
        total = len(results)

        hit_count = sum(
            result["answer_hit_at_5"]
            for result in results
        )

        mrr = sum(
            result["reciprocal_rank"]
            for result in results
        ) / total if total else 0.0

        metrics[method] = {
            "question_count": total,
            "answer_hit_at_5": (
                hit_count / total if total else 0.0
            ),
            "answer_hit_count": hit_count,
            "mrr_at_5": mrr,
            "average_retrieval_time_ms": (
                1000.0
                * np.mean(retrieval_times[method])
            )
        }

    # Save individual results.
    for method, results in all_results.items():
        output_path = OUTPUT_DIR / f"{method}_results.json"

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    metrics_path = OUTPUT_DIR / "retrieval_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Print a compact comparison.
    print("\n===== RETRIEVAL EVALUATION =====")

    print(
        f"{'Method':<20}"
        f"{'Answer Hit@5':>15}"
        f"{'MRR@5':>12}"
        f"{'Time (ms)':>13}"
    )

    for method, values in metrics.items():
        print(
            f"{method:<20}"
            f"{values['answer_hit_at_5']:>14.2%}"
            f"{values['mrr_at_5']:>12.4f}"
            f"{values['average_retrieval_time_ms']:>13.2f}"
        )

    print(
        f"\nExact-title lookup: {title_questions_found}/{title_questions} "
        f"CMOA quoted-title questions matched a record"
    )
    for qid, title, close in unmatched_titles:
        print(f"  no exact title for Q{qid}: {title!r}; closest index titles: {close}")
    print(f"Detailed results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    evaluate()