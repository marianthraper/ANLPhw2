
# # # import argparse
# # # import json
# # # import re
# # # from pathlib import Path

# # # import numpy as np
# # # import torch
# # # from rank_bm25 import BM25Okapi
# # # from sentence_transformers import SentenceTransformer
# # # from transformers import AutoModelForCausalLM, AutoTokenizer


# # # # --------------------------------------------------
# # # # Configuration & Paths
# # # # --------------------------------------------------

# # # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"
# # # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "data.json"
# # # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # # READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# # # RRF_K = 60
# # # MAX_CHUNKS_PER_DOC = 2


# # # # --------------------------------------------------
# # # # BM25 Tokenization
# # # # --------------------------------------------------

# # # def tokenize(text):
# # #     return re.findall(
# # #         r"\b[\w]+(?:['’-][\w]+)*\b",
# # #         text.lower()
# # #     )


# # # # --------------------------------------------------
# # # # Post-processing to ensure concise answers for SQuAD F1
# # # # --------------------------------------------------

# # # def clean_generated_answer(text):
# # #     """Strip conversational filler phrases to maximize token precision and F1."""
# # #     if not text:
# # #         return ""

# # #     text = text.strip()

# # #     # Remove markdown formatting
# # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # #     text = re.sub(r"^\"|\"$", "", text).strip()

# # #     # Remove common conversational preambles
# # #     patterns = [
# # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # #         r"^the answer is[:\s]*",
# # #         r"^the correct answer is[:\s]*",
# # #         r"^sure[,!]?\s*",
# # #         r"^in the (?:provided )?context[,:]?\s*",
# # #         r"^from the (?:provided )?text[,:]?\s*",
# # #     ]

# # #     for pat in patterns:
# # #         text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()

# # #     # Rejoin numbers with dots (e.g. accession numbers like "62. 19. 2" -> "62.19.2")
# # #     for _ in range(3):
# # #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# # #     # Remove trailing period if it is a short phrase/entity
# # #     if len(text.split()) <= 5 and text.endswith("."):
# # #         text = text[:-1].strip()

# # #     return text


# # # # --------------------------------------------------
# # # # Retrieval Components
# # # # --------------------------------------------------

# # # class DocumentRetriever:
# # #     def __init__(self, device):
# # #         print("Loading chunks and embedding index...")
# # #         self.chunks = []
# # #         with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
# # #             for line in f:
# # #                 if line.strip():
# # #                     self.chunks.append(json.loads(line))

# # #         self.embeddings = np.load(VECTORS_FILE)

# # #         self.metadata = []
# # #         with open(METADATA_FILE, "r", encoding="utf-8") as f:
# # #             for line in f:
# # #                 if line.strip():
# # #                     self.metadata.append(json.loads(line))

# # #         if not (
# # #             len(self.chunks) == len(self.embeddings) == len(self.metadata)
# # #         ):
# # #             raise ValueError(
# # #                 "Index mismatch: chunks, embeddings, and metadata must have "
# # #                 "the same number of entries. Regenerate the index."
# # #             )

# # #         print("Loading sentence-transformers embedding model...")
# # #         self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# # #         print("Building BM25 index...")
# # #         corpus = [tokenize(c["text"]) for c in self.chunks]
# # #         self.valid_indices = [i for i, tokens in enumerate(corpus) if tokens]
# # #         valid_corpus = [corpus[i] for i in self.valid_indices]
# # #         self.bm25 = BM25Okapi(valid_corpus)
# # #         print(f"Retriever initialized with {len(self.chunks)} chunks.")

# # #     def retrieve_dense(self, query, top_k=5):
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )
# # #         sims = self.embeddings @ query_vec
# # #         ranked_indices = np.argsort(sims)[::-1]

# # #         results = []
# # #         doc_counts = {}
# # #         for idx in ranked_indices:
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results

# # #     def retrieve_sparse(self, query, top_k=5):
# # #         tokens = tokenize(query)
# # #         if not tokens:
# # #             return []

# # #         scores = self.bm25.get_scores(tokens)
# # #         ranked_positions = np.argsort(scores)[::-1]

# # #         results = []
# # #         doc_counts = {}
# # #         for pos in ranked_positions:
# # #             idx = self.valid_indices[int(pos)]
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results

# # #     def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
# # #         # Dense ranking
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )
# # #         sims = self.embeddings @ query_vec
# # #         dense_ranked = np.argsort(sims)[::-1][:candidate_k]

# # #         # Sparse ranking
# # #         tokens = tokenize(query)
# # #         sparse_ranked = []
# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)
# # #             sparse_positions = np.argsort(scores)[::-1][:candidate_k]
# # #             sparse_ranked = [
# # #                 self.valid_indices[int(p)] for p in sparse_positions
# # #             ]

# # #         # Reciprocal Rank Fusion
# # #         rrf_scores = {}
# # #         for rank, idx in enumerate(dense_ranked, start=1):
# # #             rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
# # #         for rank, idx in enumerate(sparse_ranked, start=1):
# # #             rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

# # #         ranked_indices = sorted(
# # #             rrf_scores.keys(),
# # #             key=lambda i: rrf_scores[i],
# # #             reverse=True
# # #         )

# # #         results = []
# # #         doc_counts = {}
# # #         for idx in ranked_indices:
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results

# # #     def retrieve_hybrid_linear(self, query, top_k=5, alpha=0.5):
# # #         # Dense ranking
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )
# # #         sims = self.embeddings @ query_vec
# # #         d_min, d_max = np.min(sims), np.max(sims)
# # #         dense_norm = (sims - d_min) / (d_max - d_min + 1e-9)

# # #         # Sparse ranking
# # #         tokens = tokenize(query)
# # #         sparse_norm = np.zeros(len(self.chunks), dtype=np.float32)
# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)
# # #             s_min, s_max = np.min(scores), np.max(scores)
# # #             norm_scores = (scores - s_min) / (s_max - s_min + 1e-9)
# # #             for c_idx, pos in enumerate(self.valid_indices):
# # #                 sparse_norm[pos] = norm_scores[c_idx]

# # #         fused_scores = alpha * dense_norm + (1.0 - alpha) * sparse_norm
# # #         ranked_indices = np.argsort(fused_scores)[::-1]

# # #         results = []
# # #         doc_counts = {}
# # #         for idx in ranked_indices:
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results


# # # # --------------------------------------------------
# # # # Reader / Generator Component
# # # # --------------------------------------------------

# # # class DocumentReader:
# # #     def __init__(self, model_name, device):
# # #         self.device = device
# # #         print(f"Loading Reader LLM ({model_name}) on {device}...")
# # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# # #         dtype = torch.float16 if device == "mps" else torch.float32
# # #         self.model = AutoModelForCausalLM.from_pretrained(
# # #             model_name,
# # #             torch_dtype=dtype
# # #         ).to(device)

# # #         self.model.eval()
# # #         print("Reader LLM successfully loaded.")

# # #     def answer_question(self, question, context_chunks=None):
# # #         if context_chunks:
# # #             context_text = "\n\n".join(
# # #                 f"[Document: {c.get('title', 'Doc')}]\n{c['text']}"
# # #                 for c in context_chunks
# # #             )

# # #             # system_prompt = (
# # #             #     "You are a careful, evidence-grounded question-answering system. "
# # #             #     "Use ONLY facts explicitly supported by the context passages; do not use outside knowledge to fill gaps. "
# # #             #     "If the evidence is missing, ambiguous, contradictory, or about a different entity/event, "
# # #             #     "output exactly: INSUFFICIENT EVIDENCE. "
# # #             #     "Otherwise output only the shortest answer that fully identifies the requested fact: "
# # #             #     "an entity, name, date, accession number, amount, or number. "
# # #             #     "Do not repeat the question, explain your reasoning, or add conversational filler. "
# # #             #     "Check entity type and relation carefully, such as person versus team, phone number versus tax ID, "
# # #             #     "and event date versus page crawl date."
# # #             # )

# # #             # user_prompt = (
# # #             #     "Context passages (each passage is independent; ignore irrelevant distractors):\n"
# # #             #     f"{context_text}\n\n"
# # #             #     f"Question: {question}\n"
# # #             #     "Return only the answer or INSUFFICIENT EVIDENCE:"
# # #             # )
            

# # #             system_prompt = (
# # #             "You are a precise, evidence-grounded question-answering system. "
# # #             "Use only facts explicitly supported by the supplied context. "
# # #             "Identify the exact entity and relation asked about; do not "
# # #              "substitute a nearby person, jersey number, team, event, or date. "
# # #             "Copy names, numbers, dates, identifiers, and amounts exactly "
# # #             "as written in the context. "
# # #             "For a question asking for a name, number, date, or short fact, "
# # #             "return only that value. For a why/how question, use one concise "
# # #             "sentence. Stop after one complete sentence unless more is "
# # #             "essential to answer the question. "
# # #             "If the context does not establish the answer, give the best "
# # #             "supported partial answer. Use INSUFFICIENT EVIDENCE only when "
# # #             "no reliable answer can be derived from the context. "
# # #             "Do not use outside knowledge or invent missing details."
# # #             )

# # #             user_prompt = (
# # #             "Context passages:\n"
# # #             f"{context_text}\n\n"
# # #             f"Question: {question}\n"
# # #             "Answer:"
# # #             )

# # #         else:
# # #             system_prompt = (
# # #                 "You are a factual question-answering system. "
# # #                 "Answer concisely using internal knowledge."
# # #             )
# # #             user_prompt = f"Question: {question}\nConcise answer:"

# # #         messages = [
# # #             {"role": "system", "content": system_prompt},
# # #             {"role": "user", "content": user_prompt}
# # #         ]

# # #         prompt_str = self.tokenizer.apply_chat_template(
# # #             messages,
# # #             tokenize=False,
# # #             add_generation_prompt=True
# # #         )

# # #         inputs = self.tokenizer(prompt_str, return_tensors="pt").to(self.device)

# # #         with torch.no_grad():
# # #             outputs = self.model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=96,
# # #                 do_sample=False,
# # #                 pad_token_id=self.tokenizer.eos_token_id,
# # #                 eos_token_id=self.tokenizer.eos_token_id,
# # #             )

# # #         raw_answer = self.tokenizer.decode(
# # #             outputs[0][inputs.input_ids.shape[1]:],
# # #             skip_special_tokens=True
# # #         )

# # #         return clean_generated_answer(raw_answer)


# # # # --------------------------------------------------
# # # # Main Generation Pipeline
# # # # --------------------------------------------------

# # # def main():
# # #     parser = argparse.ArgumentParser(description="RAG Answer Generation")
# # #     parser.add_argument(
# # #         "--model",
# # #         type=str,
# # #         default=READER_MODEL_NAME,
# # #         help="Hugging Face reader model ID (verify course release-date and license rules)",
# # #     )
# # #     parser.add_argument(
# # #         "--mode",
# # #         choices=["hybrid", "hybrid_linear", "dense", "sparse", "closed_book"],
# # #         default="hybrid",
# # #         help="Retrieval mode"
# # #     )
# # #     parser.add_argument(
# # #         "--input",
# # #         type=str,
# # #         default=str(DEFAULT_INPUT_FILE),
# # #         help="Path to questions input JSON file"
# # #     )
# # #     parser.add_argument(
# # #         "--output",
# # #         type=str,
# # #         default=None,
# # #         help="Path to output JSON file"
# # #     )
# # #     parser.add_argument(
# # #         "--top_k",
# # #         type=int,
# # #         default=5,
# # #         help="Number of retrieved chunks to provide as context"
# # #     )
# # #     parser.add_argument(
# # #         "--andrewid",
# # #         type=str,
# # #         default=None,
# # #         help="If provided, output formatted for public leaderboard submission"
# # #     )
# # #     parser.add_argument(
# # #         "--max_questions",
# # #         type=int,
# # #         default=None,
# # #         help="Optional limit for rapid testing"
# # #     )

# # #     args = parser.parse_args()

# # #     device = "mps" if torch.backends.mps.is_available() else "cpu"
# # #     print(f"Executing RAG generation pipeline in [{args.mode}] mode on {device}")

# # #     output_path = (
# # #         Path(args.output)
# # #         if args.output
# # #         else DEFAULT_OUTPUT_DIR / f"system_output_{args.mode}.json"
# # #     )
# # #     output_path.parent.mkdir(parents=True, exist_ok=True)

# # #     with open(args.input, "r", encoding="utf-8") as f:
# # #         data = json.load(f)

# # #     if args.max_questions is not None:
# # #         data = data[:args.max_questions]

# # #     print(f"Loaded {len(data)} questions from {args.input}")

# # #     retriever = None
# # #     if args.mode != "closed_book":
# # #         retriever = DocumentRetriever(device)

# # #     reader = DocumentReader(args.model, device)

# # #     predictions = {}
# # #     if args.andrewid:
# # #         predictions["andrewid"] = args.andrewid

# # #     print(f"\nGenerating answers for {len(data)} questions...")
# # #     for idx, item in enumerate(data, start=1):
# # #         q_id = str(item.get("id", idx))
# # #         question = item.get("question", "")

# # #         chunks = None
# # #         if args.mode == "hybrid":
# # #             chunks = retriever.retrieve_hybrid(question, top_k=args.top_k)
# # #         elif args.mode == "hybrid_linear":
# # #             chunks = retriever.retrieve_hybrid_linear(question, top_k=args.top_k)
# # #         elif args.mode == "dense":
# # #             chunks = retriever.retrieve_dense(question, top_k=args.top_k)
# # #         elif args.mode == "sparse":
# # #             chunks = retriever.retrieve_sparse(question, top_k=args.top_k)

# # #         answer = reader.answer_question(question, context_chunks=chunks)
# # #         predictions[q_id] = answer

# # #         if idx % 25 == 0 or idx == len(data):
# # #             print(f"[{idx}/{len(data)}] Q: {question[:50]}... -> A: {answer}")

# # #     with open(output_path, "w", encoding="utf-8") as f:
# # #         json.dump(predictions, f, indent=2, ensure_ascii=False)

# # #     print(f"\nGeneration complete! Saved {len(data)} answers to: {output_path}")


# # # if __name__ == "__main__":
# # #     main()



# # # # import argparse
# # # # import json
# # # # import re
# # # # from pathlib import Path

# # # # import numpy as np
# # # # import torch
# # # # from rank_bm25 import BM25Okapi
# # # # from sentence_transformers import SentenceTransformer
# # # # from transformers import AutoModelForCausalLM, AutoTokenizer


# # # # # --------------------------------------------------
# # # # # Configuration & Paths
# # # # # --------------------------------------------------

# # # # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # # # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # # # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # # # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"
# # # # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "data.json"
# # # # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # # # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # # # READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# # # # RRF_K = 60
# # # # MAX_CHUNKS_PER_DOC = 2

# # # # # Query words that are capitalized at the beginning of a question but are
# # # # # generally not useful entity-name signals.
# # # # ENTITY_STOPWORDS = {
# # # #     "who", "what", "when", "where", "why", "how", "which",
# # # #     "is", "are", "was", "were", "does", "did", "do", "has",
# # # #     "have", "had", "can", "could", "would", "should", "the",
# # # #     "a", "an", "in", "on", "at", "for", "from", "of", "to",
# # # #     "and", "or", "by", "with", "name", "number", "date", "many",
# # # # }
# # # # EXACT_MATCH_BOOST = 0.10


# # # # # --------------------------------------------------
# # # # # BM25 Tokenization
# # # # # --------------------------------------------------

# # # # def tokenize(text):
# # # #     return re.findall(
# # # #         r"\b[\w]+(?:['’-][\w]+)*\b",
# # # #         text.lower()
# # # #     )


# # # # # --------------------------------------------------
# # # # # Post-processing to ensure concise answers for SQuAD F1
# # # # # --------------------------------------------------

# # # # def clean_generated_answer(text):
# # # #     """Strip conversational filler phrases to maximize token precision and F1."""
# # # #     if not text:
# # # #         return ""

# # # #     text = text.strip()

# # # #     # Remove markdown formatting
# # # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # # #     text = re.sub(r"^\"|\"$", "", text).strip()

# # # #     # Remove common conversational preambles
# # # #     patterns = [
# # # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # # #         r"^the answer is[:\s]*",
# # # #         r"^the correct answer is[:\s]*",
# # # #         r"^sure[,!]?\s*",
# # # #         r"^in the (?:provided )?context[,:]?\s*",
# # # #         r"^from the (?:provided )?text[,:]?\s*",
# # # #     ]

# # # #     for pat in patterns:
# # # #         text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()

# # # #     # Rejoin numbers with dots (e.g. accession numbers like "62. 19. 2" -> "62.19.2")
# # # #     for _ in range(3):
# # # #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# # # #     # Remove trailing period if it is a short phrase/entity
# # # #     if len(text.split()) <= 5 and text.endswith("."):
# # # #         text = text[:-1].strip()

# # # #     return text


# # # # # --------------------------------------------------
# # # # # Retrieval Components
# # # # # --------------------------------------------------

# # # # class DocumentRetriever:
# # # #     def __init__(self, device):
# # # #         print("Loading chunks and embedding index...")
# # # #         self.chunks = []
# # # #         with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
# # # #             for line in f:
# # # #                 if line.strip():
# # # #                     self.chunks.append(json.loads(line))

# # # #         self.embeddings = np.load(VECTORS_FILE)

# # # #         self.metadata = []
# # # #         with open(METADATA_FILE, "r", encoding="utf-8") as f:
# # # #             for line in f:
# # # #                 if line.strip():
# # # #                     self.metadata.append(json.loads(line))

# # # #         if not (
# # # #             len(self.chunks) == len(self.embeddings) == len(self.metadata)
# # # #         ):
# # # #             raise ValueError(
# # # #                 "Index mismatch: chunks, embeddings, and metadata must have "
# # # #                 "the same number of entries. Regenerate the index."
# # # #             )

# # # #         print("Loading sentence-transformers embedding model...")
# # # #         self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# # # #         print("Building BM25 index...")
# # # #         corpus = [tokenize(c["text"]) for c in self.chunks]
# # # #         self.valid_indices = [i for i, tokens in enumerate(corpus) if tokens]
# # # #         valid_corpus = [corpus[i] for i in self.valid_indices]
# # # #         self.bm25 = BM25Okapi(valid_corpus)
# # # #         print(f"Retriever initialized with {len(self.chunks)} chunks.")

# # # #     def retrieve_dense(self, query, top_k=5):
# # # #         query_vec = self.embed_model.encode(
# # # #             query,
# # # #             normalize_embeddings=True,
# # # #             convert_to_numpy=True
# # # #         )
# # # #         sims = self.embeddings @ query_vec
# # # #         ranked_indices = np.argsort(sims)[::-1]

# # # #         results = []
# # # #         doc_counts = {}
# # # #         for idx in ranked_indices:
# # # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # # #                 continue
# # # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # # #             results.append(self.chunks[idx])
# # # #             if len(results) >= top_k:
# # # #                 break
# # # #         return results

# # # #     def retrieve_sparse(self, query, top_k=5):
# # # #         tokens = tokenize(query)
# # # #         if not tokens:
# # # #             return []

# # # #         scores = self.bm25.get_scores(tokens)
# # # #         ranked_positions = np.argsort(scores)[::-1]

# # # #         results = []
# # # #         doc_counts = {}
# # # #         for pos in ranked_positions:
# # # #             idx = self.valid_indices[int(pos)]
# # # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # # #                 continue
# # # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # # #             results.append(self.chunks[idx])
# # # #             if len(results) >= top_k:
# # # #                 break
# # # #         return results

# # # #     def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
# # # #         # Dense ranking
# # # #         query_vec = self.embed_model.encode(
# # # #             query,
# # # #             normalize_embeddings=True,
# # # #             convert_to_numpy=True
# # # #         )
# # # #         sims = self.embeddings @ query_vec
# # # #         dense_ranked = np.argsort(sims)[::-1][:candidate_k]

# # # #         # Sparse ranking
# # # #         tokens = tokenize(query)
# # # #         sparse_ranked = []
# # # #         if tokens:
# # # #             scores = self.bm25.get_scores(tokens)
# # # #             sparse_positions = np.argsort(scores)[::-1][:candidate_k]
# # # #             sparse_ranked = [
# # # #                 self.valid_indices[int(p)] for p in sparse_positions
# # # #             ]

# # # #         # Reciprocal Rank Fusion
# # # #         rrf_scores = {}
# # # #         for rank, idx in enumerate(dense_ranked, start=1):
# # # #             rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
# # # #         for rank, idx in enumerate(sparse_ranked, start=1):
# # # #             rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

# # # #         ranked_indices = sorted(
# # # #             rrf_scores.keys(),
# # # #             key=lambda i: rrf_scores[i],
# # # #             reverse=True
# # # #         )

# # # #         results = []
# # # #         doc_counts = {}
# # # #         for idx in ranked_indices:
# # # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # # #                 continue
# # # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # # #             results.append(self.chunks[idx])
# # # #             if len(results) >= top_k:
# # # #                 break
# # # #         return results

# # # #     def exact_match_boost(self, query, scores):
# # # #         """Boost chunks containing exact numeric IDs or likely entity names.

# # # #         This is a small heuristic applied to the normalized hybrid scores.
# # # #         It is deliberately limited to terms explicitly present in the query.
# # # #         """
# # # #         query_tokens = tokenize(query)
# # # #         if not query_tokens:
# # # #             return scores

# # # #         # Numeric identifiers are especially important for roster, schedule,
# # # #         # and tax questions (e.g., jersey number 96 or a tax form number).
# # # #         numeric_terms = {
# # # #             token for token in query_tokens if any(ch.isdigit() for ch in token)
# # # #         }

# # # #         # Capture capitalized words in the original question as likely names,
# # # #         # excluding common question words and generic field labels.
# # # #         capitalized_terms = re.findall(r"\b[A-Z][A-Za-z0-9'’-]*\b", query)
# # # #         entity_terms = {
# # # #             token.lower() for token in capitalized_terms
# # # #             if token.lower() not in ENTITY_STOPWORDS and len(token) >= 3
# # # #         }
# # # #         boost_terms = numeric_terms | entity_terms
# # # #         if not boost_terms:
# # # #             return scores

# # # #         boosted = scores.copy()
# # # #         for idx, chunk in enumerate(self.chunks):
# # # #             chunk_tokens = set(tokenize(chunk.get("text", "")))
# # # #             matches = boost_terms.intersection(chunk_tokens)
# # # #             if matches:
# # # #                 # Cap the boost so long names cannot dominate the ranker.
# # # #                 boosted[idx] += EXACT_MATCH_BOOST * min(len(matches), 3)

# # # #         return boosted

# # # #     def retrieve_hybrid_linear(self, query, top_k=5, alpha=0.5):
# # # #         # Dense ranking
# # # #         query_vec = self.embed_model.encode(
# # # #             query,
# # # #             normalize_embeddings=True,
# # # #             convert_to_numpy=True
# # # #         )
# # # #         sims = self.embeddings @ query_vec
# # # #         d_min, d_max = np.min(sims), np.max(sims)
# # # #         dense_norm = (sims - d_min) / (d_max - d_min + 1e-9)

# # # #         # Sparse ranking
# # # #         tokens = tokenize(query)
# # # #         sparse_norm = np.zeros(len(self.chunks), dtype=np.float32)
# # # #         if tokens:
# # # #             scores = self.bm25.get_scores(tokens)
# # # #             s_min, s_max = np.min(scores), np.max(scores)
# # # #             norm_scores = (scores - s_min) / (s_max - s_min + 1e-9)
# # # #             for c_idx, pos in enumerate(self.valid_indices):
# # # #                 sparse_norm[pos] = norm_scores[c_idx]

# # # #         fused_scores = alpha * dense_norm + (1.0 - alpha) * sparse_norm
# # # #         fused_scores = self.exact_match_boost(query, fused_scores)
# # # #         ranked_indices = np.argsort(fused_scores)[::-1]

# # # #         results = []
# # # #         doc_counts = {}
# # # #         for idx in ranked_indices:
# # # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # # #                 continue
# # # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # # #             results.append(self.chunks[idx])
# # # #             if len(results) >= top_k:
# # # #                 break
# # # #         return results


# # # # # --------------------------------------------------
# # # # # Reader / Generator Component
# # # # # --------------------------------------------------

# # # # class DocumentReader:
# # # #     def __init__(self, model_name, device):
# # # #         self.device = device
# # # #         print(f"Loading Reader LLM ({model_name}) on {device}...")
# # # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# # # #         dtype = torch.float16 if device == "mps" else torch.float32
# # # #         self.model = AutoModelForCausalLM.from_pretrained(
# # # #             model_name,
# # # #             torch_dtype=dtype
# # # #         ).to(device)

# # # #         self.model.eval()
# # # #         print("Reader LLM successfully loaded.")

# # # #     def answer_question(self, question, context_chunks=None):
# # # #         if context_chunks:
# # # #             context_text = "\n\n".join(
# # # #                 f"[Document: {c.get('title', 'Doc')}]\n{c['text']}"
# # # #                 for c in context_chunks
# # # #             )

# # # #             question_lower = question.lower()
# # # #             short_fact_patterns = (
# # # #                 "who ", "what is the name", "which player", "which person",
# # # #                 "what number", "how many", "what date", "when did",
# # # #                 "what year", "how much", "what was the", "which team",
# # # #             )
# # # #             is_short_fact = any(p in question_lower for p in short_fact_patterns)

# # # #             system_prompt = (
# # # #                 "You are a precise, evidence-grounded question-answering system. "
# # # #                 "Use only facts explicitly supported by the supplied context; do not use outside knowledge. "
# # # #                 "Identify the exact entity and relation asked about. Do not substitute a nearby person, "
# # # #                 "jersey number, team, event, tax field, or date. "
# # # #                 "Copy names, numbers, identifiers, and dates exactly as written in the context. "
# # # #                 "For a question asking for a name, number, date, year, amount, or short fact, return only that value. "
# # # #                 "For a why/how question that requires explanation, answer in one concise complete sentence. "
# # # #                 "Stop after one complete sentence unless more is essential to answer the question. "
# # # #                 "If the context supports a partial answer but not every requested detail, provide only the supported part. "
# # # #                 "Use INSUFFICIENT EVIDENCE only when the context contains no reliable evidence for an answer. "
# # # #                 "Never invent missing details or explain your reasoning."
# # # #             )

# # # #             answer_style = (
# # # #                 "Return only the requested name, number, date, or short fact."
# # # #                 if is_short_fact else
# # # #                 "Return a concise answer in at most one complete sentence."
# # # #             )
# # # #             user_prompt = (
# # # #                 "Context passages (each passage is independent; use the most relevant evidence):\n"
# # # #                 f"{context_text}\n\n"
# # # #                 f"Question: {question}\n"
# # # #                 f"Answer instructions: {answer_style}\n"
# # # #                 "Answer:"
# # # #             )
# # # #         else:
# # # #             system_prompt = (
# # # #                 "You are a factual question-answering system. "
# # # #                 "Answer concisely using internal knowledge."
# # # #             )
# # # #             user_prompt = f"Question: {question}\nConcise answer:"

# # # #         messages = [
# # # #             {"role": "system", "content": system_prompt},
# # # #             {"role": "user", "content": user_prompt}
# # # #         ]

# # # #         prompt_str = self.tokenizer.apply_chat_template(
# # # #             messages,
# # # #             tokenize=False,
# # # #             add_generation_prompt=True
# # # #         )

# # # #         inputs = self.tokenizer(prompt_str, return_tensors="pt").to(self.device)

# # # #         with torch.no_grad():
# # # #             outputs = self.model.generate(
# # # #                 **inputs,
# # # #                 max_new_tokens=96,
# # # #                 do_sample=False,
# # # #                 pad_token_id=self.tokenizer.eos_token_id,
# # # #                 eos_token_id=self.tokenizer.eos_token_id,
# # # #             )

# # # #         raw_answer = self.tokenizer.decode(
# # # #             outputs[0][inputs.input_ids.shape[1]:],
# # # #             skip_special_tokens=True
# # # #         )

# # # #         return clean_generated_answer(raw_answer)


# # # # # --------------------------------------------------
# # # # # Main Generation Pipeline
# # # # # --------------------------------------------------

# # # # def main():
# # # #     parser = argparse.ArgumentParser(description="RAG Answer Generation")
# # # #     parser.add_argument(
# # # #         "--model",
# # # #         type=str,
# # # #         default=READER_MODEL_NAME,
# # # #         help="Hugging Face reader model ID (verify course release-date and license rules)",
# # # #     )
# # # #     parser.add_argument(
# # # #         "--mode",
# # # #         choices=["hybrid", "hybrid_linear", "dense", "sparse", "closed_book"],
# # # #         default="hybrid",
# # # #         help="Retrieval mode"
# # # #     )
# # # #     parser.add_argument(
# # # #         "--input",
# # # #         type=str,
# # # #         default=str(DEFAULT_INPUT_FILE),
# # # #         help="Path to questions input JSON file"
# # # #     )
# # # #     parser.add_argument(
# # # #         "--output",
# # # #         type=str,
# # # #         default=None,
# # # #         help="Path to output JSON file"
# # # #     )
# # # #     parser.add_argument(
# # # #         "--top_k",
# # # #         type=int,
# # # #         default=5,
# # # #         help="Number of retrieved chunks to provide as context"
# # # #     )
# # # #     parser.add_argument(
# # # #         "--andrewid",
# # # #         type=str,
# # # #         default=None,
# # # #         help="If provided, output formatted for public leaderboard submission"
# # # #     )
# # # #     parser.add_argument(
# # # #         "--max_questions",
# # # #         type=int,
# # # #         default=None,
# # # #         help="Optional limit for rapid testing"
# # # #     )

# # # #     args = parser.parse_args()

# # # #     device = "mps" if torch.backends.mps.is_available() else "cpu"
# # # #     print(f"Executing RAG generation pipeline in [{args.mode}] mode on {device}")

# # # #     output_path = (
# # # #         Path(args.output)
# # # #         if args.output
# # # #         else DEFAULT_OUTPUT_DIR / f"system_output_{args.mode}.json"
# # # #     )
# # # #     output_path.parent.mkdir(parents=True, exist_ok=True)

# # # #     with open(args.input, "r", encoding="utf-8") as f:
# # # #         data = json.load(f)

# # # #     if args.max_questions is not None:
# # # #         data = data[:args.max_questions]

# # # #     print(f"Loaded {len(data)} questions from {args.input}")

# # # #     retriever = None
# # # #     if args.mode != "closed_book":
# # # #         retriever = DocumentRetriever(device)

# # # #     reader = DocumentReader(args.model, device)

# # # #     predictions = {}
# # # #     if args.andrewid:
# # # #         predictions["andrewid"] = args.andrewid

# # # #     print(f"\nGenerating answers for {len(data)} questions...")
# # # #     for idx, item in enumerate(data, start=1):
# # # #         q_id = str(item.get("id", idx))
# # # #         question = item.get("question", "")

# # # #         chunks = None
# # # #         if args.mode == "hybrid":
# # # #             chunks = retriever.retrieve_hybrid(question, top_k=args.top_k)
# # # #         elif args.mode == "hybrid_linear":
# # # #             chunks = retriever.retrieve_hybrid_linear(question, top_k=args.top_k)
# # # #         elif args.mode == "dense":
# # # #             chunks = retriever.retrieve_dense(question, top_k=args.top_k)
# # # #         elif args.mode == "sparse":
# # # #             chunks = retriever.retrieve_sparse(question, top_k=args.top_k)

# # # #         answer = reader.answer_question(question, context_chunks=chunks)
# # # #         predictions[q_id] = answer

# # # #         if idx % 25 == 0 or idx == len(data):
# # # #             print(f"[{idx}/{len(data)}] Q: {question[:50]}... -> A: {answer}")

# # # #     with open(output_path, "w", encoding="utf-8") as f:
# # # #         json.dump(predictions, f, indent=2, ensure_ascii=False)

# # # #     print(f"\nGeneration complete! Saved {len(data)} answers to: {output_path}")


# # # # if __name__ == "__main__":
# # # #     main()



# # # import argparse
# # # import json
# # # import re
# # # from pathlib import Path

# # # import numpy as np
# # # import torch
# # # from rank_bm25 import BM25Okapi
# # # from sentence_transformers import CrossEncoder, SentenceTransformer
# # # from transformers import AutoModelForCausalLM, AutoTokenizer


# # # # --------------------------------------------------
# # # # Configuration & Paths
# # # # --------------------------------------------------

# # # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"
# # # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "data.json"
# # # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # # READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# # # RRF_K = 60
# # # MAX_CHUNKS_PER_DOC = 2

# # # # Query words that are capitalized at the beginning of a question but are
# # # # generally not useful entity-name signals.
# # # ENTITY_STOPWORDS = {
# # #     "who", "what", "when", "where", "why", "how", "which",
# # #     "is", "are", "was", "were", "does", "did", "do", "has",
# # #     "have", "had", "can", "could", "would", "should", "the",
# # #     "a", "an", "in", "on", "at", "for", "from", "of", "to",
# # #     "and", "or", "by", "with", "name", "number", "date", "many",
# # # }
# # # EXACT_MATCH_BOOST = 0.10
# # # DEFAULT_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# # # RERANK_CANDIDATE_K = 20


# # # # --------------------------------------------------
# # # # BM25 Tokenization
# # # # --------------------------------------------------

# # # def tokenize(text):
# # #     return re.findall(
# # #         r"\b[\w]+(?:['’-][\w]+)*\b",
# # #         text.lower()
# # #     )


# # # # --------------------------------------------------
# # # # Post-processing to ensure concise answers for SQuAD F1
# # # # --------------------------------------------------

# # # def clean_generated_answer(text):
# # #     """Strip conversational filler phrases to maximize token precision and F1."""
# # #     if not text:
# # #         return ""

# # #     text = text.strip()

# # #     # Remove markdown formatting
# # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # #     text = re.sub(r"^\"|\"$", "", text).strip()

# # #     # Remove common conversational preambles
# # #     patterns = [
# # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # #         r"^the answer is[:\s]*",
# # #         r"^the correct answer is[:\s]*",
# # #         r"^sure[,!]?\s*",
# # #         r"^in the (?:provided )?context[,:]?\s*",
# # #         r"^from the (?:provided )?text[,:]?\s*",
# # #     ]

# # #     for pat in patterns:
# # #         text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()

# # #     # Rejoin numbers with dots (e.g. accession numbers like "62. 19. 2" -> "62.19.2")
# # #     for _ in range(3):
# # #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# # #     # Remove trailing period if it is a short phrase/entity
# # #     if len(text.split()) <= 5 and text.endswith("."):
# # #         text = text[:-1].strip()

# # #     return text


# # # # --------------------------------------------------
# # # # Retrieval Components
# # # # --------------------------------------------------

# # # class DocumentRetriever:
# # #     def __init__(self, device, use_reranker=False, reranker_model_name=DEFAULT_RERANKER_MODEL_NAME):
# # #         print("Loading chunks and embedding index...")
# # #         self.chunks = []
# # #         with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
# # #             for line in f:
# # #                 if line.strip():
# # #                     self.chunks.append(json.loads(line))

# # #         self.embeddings = np.load(VECTORS_FILE)

# # #         self.metadata = []
# # #         with open(METADATA_FILE, "r", encoding="utf-8") as f:
# # #             for line in f:
# # #                 if line.strip():
# # #                     self.metadata.append(json.loads(line))

# # #         if not (
# # #             len(self.chunks) == len(self.embeddings) == len(self.metadata)
# # #         ):
# # #             raise ValueError(
# # #                 "Index mismatch: chunks, embeddings, and metadata must have "
# # #                 "the same number of entries. Regenerate the index."
# # #             )

# # #         print("Loading sentence-transformers embedding model...")
# # #         self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# # #         print("Building BM25 index...")
# # #         corpus = [tokenize(c["text"]) for c in self.chunks]
# # #         self.valid_indices = [i for i, tokens in enumerate(corpus) if tokens]
# # #         valid_corpus = [corpus[i] for i in self.valid_indices]
# # #         self.bm25 = BM25Okapi(valid_corpus)

# # #         self.reranker = None
# # #         if use_reranker:
# # #             print(f"Loading cross-encoder reranker ({reranker_model_name})...")
# # #             self.reranker = CrossEncoder(reranker_model_name, device=device)

# # #         print(f"Retriever initialized with {len(self.chunks)} chunks.")

# # #     def retrieve_dense(self, query, top_k=5):
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )
# # #         sims = self.embeddings @ query_vec
# # #         ranked_indices = np.argsort(sims)[::-1]

# # #         results = []
# # #         doc_counts = {}
# # #         for idx in ranked_indices:
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results

# # #     def retrieve_sparse(self, query, top_k=5):
# # #         tokens = tokenize(query)
# # #         if not tokens:
# # #             return []

# # #         scores = self.bm25.get_scores(tokens)
# # #         ranked_positions = np.argsort(scores)[::-1]

# # #         results = []
# # #         doc_counts = {}
# # #         for pos in ranked_positions:
# # #             idx = self.valid_indices[int(pos)]
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results

# # #     def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
# # #         # Dense ranking
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )
# # #         sims = self.embeddings @ query_vec
# # #         dense_ranked = np.argsort(sims)[::-1][:candidate_k]

# # #         # Sparse ranking
# # #         tokens = tokenize(query)
# # #         sparse_ranked = []
# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)
# # #             sparse_positions = np.argsort(scores)[::-1][:candidate_k]
# # #             sparse_ranked = [
# # #                 self.valid_indices[int(p)] for p in sparse_positions
# # #             ]

# # #         # Reciprocal Rank Fusion
# # #         rrf_scores = {}
# # #         for rank, idx in enumerate(dense_ranked, start=1):
# # #             rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
# # #         for rank, idx in enumerate(sparse_ranked, start=1):
# # #             rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

# # #         ranked_indices = sorted(
# # #             rrf_scores.keys(),
# # #             key=lambda i: rrf_scores[i],
# # #             reverse=True
# # #         )

# # #         results = []
# # #         doc_counts = {}
# # #         for idx in ranked_indices:
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results

# # #     def exact_match_boost(self, query, scores):
# # #         """Boost chunks containing exact numeric IDs or likely entity names.

# # #         This is a small heuristic applied to the normalized hybrid scores.
# # #         It is deliberately limited to terms explicitly present in the query.
# # #         """
# # #         query_tokens = tokenize(query)
# # #         if not query_tokens:
# # #             return scores

# # #         # Numeric identifiers are especially important for roster, schedule,
# # #         # and tax questions (e.g., jersey number 96 or a tax form number).
# # #         numeric_terms = {
# # #             token for token in query_tokens if any(ch.isdigit() for ch in token)
# # #         }

# # #         # Capture capitalized words in the original question as likely names,
# # #         # excluding common question words and generic field labels.
# # #         capitalized_terms = re.findall(r"\b[A-Z][A-Za-z0-9'’-]*\b", query)
# # #         entity_terms = {
# # #             token.lower() for token in capitalized_terms
# # #             if token.lower() not in ENTITY_STOPWORDS and len(token) >= 3
# # #         }
# # #         boost_terms = numeric_terms | entity_terms
# # #         if not boost_terms:
# # #             return scores

# # #         boosted = scores.copy()
# # #         for idx, chunk in enumerate(self.chunks):
# # #             chunk_tokens = set(tokenize(chunk.get("text", "")))
# # #             matches = boost_terms.intersection(chunk_tokens)
# # #             if matches:
# # #                 # Cap the boost so long names cannot dominate the ranker.
# # #                 boosted[idx] += EXACT_MATCH_BOOST * min(len(matches), 3)

# # #         return boosted

# # #     def rerank_candidates(self, query, candidates, top_k=5):
# # #         """Rerank retrieved passages with a cross-encoder relevance model."""
# # #         if self.reranker is None or not candidates:
# # #             return candidates[:top_k]

# # #         pairs = [
# # #             (query, str(chunk.get("text", "")))
# # #             for chunk in candidates
# # #         ]
# # #         scores = self.reranker.predict(pairs, show_progress_bar=False)
# # #         ranked = sorted(
# # #             zip(scores, candidates),
# # #             key=lambda item: float(item[0]),
# # #             reverse=True,
# # #         )

# # #         # Avoid returning several chunks from the same source document.
# # #         results = []
# # #         seen_documents = set()
# # #         for score, chunk in ranked:
# # #             doc_id = chunk.get("document_id", chunk.get("chunk_id"))
# # #             if doc_id in seen_documents:
# # #                 continue
# # #             seen_documents.add(doc_id)
# # #             results.append(chunk)
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results

# # #     def retrieve_hybrid_linear(self, query, top_k=5, alpha=0.5):
# # #         # Dense ranking
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )
# # #         sims = self.embeddings @ query_vec
# # #         d_min, d_max = np.min(sims), np.max(sims)
# # #         dense_norm = (sims - d_min) / (d_max - d_min + 1e-9)

# # #         # Sparse ranking
# # #         tokens = tokenize(query)
# # #         sparse_norm = np.zeros(len(self.chunks), dtype=np.float32)
# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)
# # #             s_min, s_max = np.min(scores), np.max(scores)
# # #             norm_scores = (scores - s_min) / (s_max - s_min + 1e-9)
# # #             for c_idx, pos in enumerate(self.valid_indices):
# # #                 sparse_norm[pos] = norm_scores[c_idx]

# # #         fused_scores = alpha * dense_norm + (1.0 - alpha) * sparse_norm
# # #         fused_scores = self.exact_match_boost(query, fused_scores)
# # #         ranked_indices = np.argsort(fused_scores)[::-1]

# # #         results = []
# # #         doc_counts = {}
# # #         for idx in ranked_indices:
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])
# # #             if len(results) >= top_k:
# # #                 break
# # #         return results


# # # # --------------------------------------------------
# # # # Reader / Generator Component
# # # # --------------------------------------------------

# # # class DocumentReader:
# # #     def __init__(self, model_name, device):
# # #         self.device = device
# # #         print(f"Loading Reader LLM ({model_name}) on {device}...")
# # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# # #         dtype = torch.float16 if device == "mps" else torch.float32
# # #         self.model = AutoModelForCausalLM.from_pretrained(
# # #             model_name,
# # #             torch_dtype=dtype
# # #         ).to(device)

# # #         self.model.eval()
# # #         print("Reader LLM successfully loaded.")

# # #     def answer_question(self, question, context_chunks=None):
# # #         if context_chunks:
# # #             context_text = "\n\n".join(
# # #                 f"[Document: {c.get('title', 'Doc')}]\n{c['text']}"
# # #                 for c in context_chunks
# # #             )

# # #             question_lower = question.lower()
# # #             short_fact_patterns = (
# # #                 "who ", "what is the name", "which player", "which person",
# # #                 "what number", "how many", "what date", "when did",
# # #                 "what year", "how much", "what was the", "which team",
# # #             )
# # #             is_short_fact = any(p in question_lower for p in short_fact_patterns)

# # #             system_prompt = (
# # #                 "You are a precise, evidence-grounded question-answering system. "
# # #                 "Use only facts explicitly supported by the supplied context; do not use outside knowledge. "
# # #                 "Identify the exact entity and relation asked about. Do not substitute a nearby person, "
# # #                 "jersey number, team, event, tax field, or date. "
# # #                 "Copy names, numbers, identifiers, and dates exactly as written in the context. "
# # #                 "For a question asking for a name, number, date, year, amount, or short fact, return only that value. "
# # #                 "For a why/how question that requires explanation, answer in one concise complete sentence. "
# # #                 "Stop after one complete sentence unless more is essential to answer the question. "
# # #                 "If the context supports a partial answer but not every requested detail, provide only the supported part. "
# # #                 "Use INSUFFICIENT EVIDENCE only when the context contains no reliable evidence for an answer. "
# # #                 "Never invent missing details or explain your reasoning."
# # #             )

# # #             answer_style = (
# # #                 "Return only the requested name, number, date, or short fact."
# # #                 if is_short_fact else
# # #                 "Return a concise answer in at most one complete sentence."
# # #             )
# # #             user_prompt = (
# # #                 "Context passages (each passage is independent; use the most relevant evidence):\n"
# # #                 f"{context_text}\n\n"
# # #                 f"Question: {question}\n"
# # #                 f"Answer instructions: {answer_style}\n"
# # #                 "Answer:"
# # #             )
# # #         else:
# # #             system_prompt = (
# # #                 "You are a factual question-answering system. "
# # #                 "Answer concisely using internal knowledge."
# # #             )
# # #             user_prompt = f"Question: {question}\nConcise answer:"

# # #         messages = [
# # #             {"role": "system", "content": system_prompt},
# # #             {"role": "user", "content": user_prompt}
# # #         ]

# # #         prompt_str = self.tokenizer.apply_chat_template(
# # #             messages,
# # #             tokenize=False,
# # #             add_generation_prompt=True
# # #         )

# # #         inputs = self.tokenizer(prompt_str, return_tensors="pt").to(self.device)

# # #         with torch.no_grad():
# # #             outputs = self.model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=96,
# # #                 do_sample=False,
# # #                 pad_token_id=self.tokenizer.eos_token_id,
# # #                 eos_token_id=self.tokenizer.eos_token_id,
# # #             )

# # #         raw_answer = self.tokenizer.decode(
# # #             outputs[0][inputs.input_ids.shape[1]:],
# # #             skip_special_tokens=True
# # #         )

# # #         return clean_generated_answer(raw_answer)


# # # # --------------------------------------------------
# # # # Main Generation Pipeline
# # # # --------------------------------------------------

# # # def main():
# # #     parser = argparse.ArgumentParser(description="RAG Answer Generation")
# # #     parser.add_argument(
# # #         "--model",
# # #         type=str,
# # #         default=READER_MODEL_NAME,
# # #         help="Hugging Face reader model ID (verify course release-date and license rules)",
# # #     )
# # #     parser.add_argument(
# # #         "--mode",
# # #         choices=["hybrid", "hybrid_linear", "dense", "sparse", "closed_book"],
# # #         default="hybrid",
# # #         help="Retrieval mode"
# # #     )
# # #     parser.add_argument(
# # #         "--input",
# # #         type=str,
# # #         default=str(DEFAULT_INPUT_FILE),
# # #         help="Path to questions input JSON file"
# # #     )
# # #     parser.add_argument(
# # #         "--output",
# # #         type=str,
# # #         default=None,
# # #         help="Path to output JSON file"
# # #     )
# # #     parser.add_argument(
# # #         "--top_k",
# # #         type=int,
# # #         default=5,
# # #         help="Number of retrieved chunks to provide as context"
# # #     )
# # #     parser.add_argument(
# # #         "--rerank",
# # #         action="store_true",
# # #         help=(
# # #             "Rerank the top 20 retrieved candidates with a cross-encoder "
# # #             "before selecting context passages"
# # #         ),
# # #     )
# # #     parser.add_argument(
# # #         "--reranker_model",
# # #         type=str,
# # #         default=DEFAULT_RERANKER_MODEL_NAME,
# # #         help="Hugging Face cross-encoder model used when --rerank is enabled",
# # #     )
# # #     parser.add_argument(
# # #         "--andrewid",
# # #         type=str,
# # #         default=None,
# # #         help="If provided, output formatted for public leaderboard submission"
# # #     )
# # #     parser.add_argument(
# # #         "--max_questions",
# # #         type=int,
# # #         default=None,
# # #         help="Optional limit for rapid testing"
# # #     )

# # #     args = parser.parse_args()

# # #     device = "mps" if torch.backends.mps.is_available() else "cpu"
# # #     print(f"Executing RAG generation pipeline in [{args.mode}] mode on {device}")

# # #     output_path = (
# # #         Path(args.output)
# # #         if args.output
# # #         else DEFAULT_OUTPUT_DIR / f"system_output_{args.mode}.json"
# # #     )
# # #     output_path.parent.mkdir(parents=True, exist_ok=True)

# # #     with open(args.input, "r", encoding="utf-8") as f:
# # #         data = json.load(f)

# # #     if args.max_questions is not None:
# # #         data = data[:args.max_questions]

# # #     print(f"Loaded {len(data)} questions from {args.input}")

# # #     retriever = None
# # #     if args.mode != "closed_book":
# # #         retriever = DocumentRetriever(
# # #             device,
# # #             use_reranker=args.rerank,
# # #             reranker_model_name=args.reranker_model,
# # #         )

# # #     reader = DocumentReader(args.model, device)

# # #     predictions = {}
# # #     if args.andrewid:
# # #         predictions["andrewid"] = args.andrewid

# # #     print(f"\nGenerating answers for {len(data)} questions...")
# # #     for idx, item in enumerate(data, start=1):
# # #         q_id = str(item.get("id", idx))
# # #         question = item.get("question", "")

# # #         chunks = None
# # #         retrieval_k = RERANK_CANDIDATE_K if args.rerank else args.top_k
# # #         if args.mode == "hybrid":
# # #             chunks = retriever.retrieve_hybrid(question, top_k=retrieval_k)
# # #         elif args.mode == "hybrid_linear":
# # #             chunks = retriever.retrieve_hybrid_linear(question, top_k=retrieval_k)
# # #         elif args.mode == "dense":
# # #             chunks = retriever.retrieve_dense(question, top_k=retrieval_k)
# # #         elif args.mode == "sparse":
# # #             chunks = retriever.retrieve_sparse(question, top_k=retrieval_k)

# # #         if args.rerank and chunks:
# # #             chunks = retriever.rerank_candidates(
# # #                 question, chunks, top_k=args.top_k
# # #             )

# # #         answer = reader.answer_question(question, context_chunks=chunks)
# # #         predictions[q_id] = answer

# # #         if idx % 25 == 0 or idx == len(data):
# # #             print(f"[{idx}/{len(data)}] Q: {question[:50]}... -> A: {answer}")

# # #     with open(output_path, "w", encoding="utf-8") as f:
# # #         json.dump(predictions, f, indent=2, ensure_ascii=False)

# # #     print(f"\nGeneration complete! Saved {len(data)} answers to: {output_path}")


# # # if __name__ == "__main__":
# # #     main()
# # # import argparse
# # # import json
# # # import re
# # # from pathlib import Path

# # # import numpy as np
# # # import torch
# # # from rank_bm25 import BM25Okapi
# # # from sentence_transformers import CrossEncoder, SentenceTransformer
# # # from transformers import AutoModelForCausalLM, AutoTokenizer


# # # # --------------------------------------------------
# # # # Configuration & Paths
# # # # --------------------------------------------------

# # # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"

# # # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "data.json"
# # # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # # READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# # # DEFAULT_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# # # RRF_K = 60
# # # MAX_CHUNKS_PER_DOC = 2
# # # RERANK_CANDIDATE_K = 20
# # # RERANK_BATCH_SIZE = 16

# # # # Query words that are generally not useful as entity-name signals.
# # # ENTITY_STOPWORDS = {
# # #     "who", "what", "when", "where", "why", "how", "which",
# # #     "is", "are", "was", "were", "does", "did", "do", "has",
# # #     "have", "had", "can", "could", "would", "should", "the",
# # #     "a", "an", "in", "on", "at", "for", "from", "of", "to",
# # #     "and", "or", "by", "with", "name", "number", "date", "many",
# # # }

# # # EXACT_MATCH_BOOST = 0.10


# # # # --------------------------------------------------
# # # # BM25 Tokenization
# # # # --------------------------------------------------

# # # def tokenize(text):
# # #     """Tokenize text for BM25 retrieval."""
# # #     return re.findall(
# # #         r"\b[\w]+(?:['’-][\w]+)*\b",
# # #         text.lower(),
# # #     )


# # # # --------------------------------------------------
# # # # Answer Post-processing
# # # # --------------------------------------------------

# # # def clean_generated_answer(text):
# # #     """Remove conversational filler and normalize short answers."""
# # #     if not text:
# # #         return ""

# # #     text = text.strip()

# # #     # Remove markdown formatting and surrounding quotation marks.
# # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # #     text = re.sub(r'^"|"$', "", text).strip()

# # #     # Remove common conversational preambles.
# # #     patterns = [
# # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # #         r"^the answer is[:\s]*",
# # #         r"^the correct answer is[:\s]*",
# # #         r"^sure[,!]?\s*",
# # #         r"^in the (?:provided )?context[,:]?\s*",
# # #         r"^from the (?:provided )?text[,:]?\s*",
# # #     ]

# # #     for pattern in patterns:
# # #         text = re.sub(
# # #             pattern,
# # #             "",
# # #             text,
# # #             flags=re.IGNORECASE,
# # #         ).strip()

# # #     # Rejoin numbers with dots, e.g. "62. 19. 2" -> "62.19.2".
# # #     for _ in range(3):
# # #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# # #     # Remove a trailing period from short entity-style answers.
# # #     if len(text.split()) <= 5 and text.endswith("."):
# # #         text = text[:-1].strip()

# # #     return text


# # # # --------------------------------------------------
# # # # Retrieval Components
# # # # --------------------------------------------------

# # # class DocumentRetriever:
# # #     def __init__(
# # #         self,
# # #         device,
# # #         use_reranker=False,
# # #         reranker_model_name=DEFAULT_RERANKER_MODEL_NAME,
# # #     ):
# # #         print("Loading chunks and embedding index...")

# # #         self.chunks = []
# # #         with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
# # #             for line in file:
# # #                 if line.strip():
# # #                     self.chunks.append(json.loads(line))

# # #         self.embeddings = np.load(VECTORS_FILE)

# # #         self.metadata = []
# # #         with open(METADATA_FILE, "r", encoding="utf-8") as file:
# # #             for line in file:
# # #                 if line.strip():
# # #                     self.metadata.append(json.loads(line))

# # #         if not (
# # #             len(self.chunks)
# # #             == len(self.embeddings)
# # #             == len(self.metadata)
# # #         ):
# # #             raise ValueError(
# # #                 "Index mismatch: chunks, embeddings, and metadata must "
# # #                 "have the same number of entries. Regenerate the index."
# # #             )

# # #         if len(self.chunks) == 0:
# # #             raise ValueError(
# # #                 "The chunk index is empty. Check the processed corpus."
# # #             )

# # #         print("Loading sentence-transformers embedding model...")
# # #         self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# # #         print("Building BM25 index...")
# # #         corpus = [
# # #             tokenize(chunk.get("text", ""))
# # #             for chunk in self.chunks
# # #         ]

# # #         self.valid_indices = [
# # #             index
# # #             for index, tokens in enumerate(corpus)
# # #             if tokens
# # #         ]

# # #         valid_corpus = [
# # #             corpus[index]
# # #             for index in self.valid_indices
# # #         ]

# # #         if not valid_corpus:
# # #             raise ValueError(
# # #                 "No non-empty text chunks are available for BM25 indexing."
# # #             )

# # #         self.bm25 = BM25Okapi(valid_corpus)

# # #         self.reranker = None

# # #         if use_reranker:
# # #             print(
# # #                 "Loading cross-encoder reranker "
# # #                 f"({reranker_model_name}) on {device}..."
# # #             )
# # #             self.reranker = CrossEncoder(
# # #                 reranker_model_name,
# # #                 device=device,
# # #             )

# # #         print(
# # #             f"Retriever initialized with {len(self.chunks)} chunks."
# # #         )

# # #     # --------------------------------------------------
# # #     # Dense Retrieval
# # #     # --------------------------------------------------

# # #     def retrieve_dense(self, query, top_k=5):
# # #         """Retrieve passages using embedding similarity."""
# # #         if top_k <= 0:
# # #             return []

# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True,
# # #         )

# # #         similarities = self.embeddings @ query_vec
# # #         ranked_indices = np.argsort(similarities)[::-1]

# # #         results = []
# # #         doc_counts = {}

# # #         for index in ranked_indices:
# # #             index = int(index)

# # #             doc_id = self.metadata[index].get(
# # #                 "document_id",
# # #                 str(index),
# # #             )

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[index])

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results

# # #     # --------------------------------------------------
# # #     # Sparse Retrieval
# # #     # --------------------------------------------------

# # #     def retrieve_sparse(self, query, top_k=5):
# # #         """Retrieve passages using BM25."""
# # #         if top_k <= 0:
# # #             return []

# # #         tokens = tokenize(query)

# # #         if not tokens:
# # #             return []

# # #         scores = self.bm25.get_scores(tokens)
# # #         ranked_positions = np.argsort(scores)[::-1]

# # #         results = []
# # #         doc_counts = {}

# # #         for position in ranked_positions:
# # #             index = self.valid_indices[int(position)]

# # #             doc_id = self.metadata[index].get(
# # #                 "document_id",
# # #                 str(index),
# # #             )

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[index])

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results

# # #     # --------------------------------------------------
# # #     # Hybrid Retrieval: Reciprocal Rank Fusion
# # #     # --------------------------------------------------

# # #     def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
# # #         """Combine dense and sparse rankings using RRF."""
# # #         if top_k <= 0:
# # #             return []

# # #         # Dense ranking.
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True,
# # #         )

# # #         similarities = self.embeddings @ query_vec

# # #         dense_ranked = np.argsort(similarities)[::-1][
# # #             :candidate_k
# # #         ]

# # #         # Sparse ranking.
# # #         tokens = tokenize(query)
# # #         sparse_ranked = []

# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)

# # #             sparse_positions = np.argsort(scores)[::-1][
# # #                 :candidate_k
# # #             ]

# # #             sparse_ranked = [
# # #                 self.valid_indices[int(position)]
# # #                 for position in sparse_positions
# # #             ]

# # #         # Reciprocal Rank Fusion.
# # #         rrf_scores = {}

# # #         for rank, index in enumerate(dense_ranked, start=1):
# # #             index = int(index)
# # #             rrf_scores[index] = (
# # #                 rrf_scores.get(index, 0.0)
# # #                 + 1.0 / (RRF_K + rank)
# # #             )

# # #         for rank, index in enumerate(sparse_ranked, start=1):
# # #             rrf_scores[index] = (
# # #                 rrf_scores.get(index, 0.0)
# # #                 + 1.0 / (RRF_K + rank)
# # #             )

# # #         ranked_indices = sorted(
# # #             rrf_scores.keys(),
# # #             key=lambda index: rrf_scores[index],
# # #             reverse=True,
# # #         )

# # #         results = []
# # #         doc_counts = {}

# # #         for index in ranked_indices:
# # #             doc_id = self.metadata[index].get(
# # #                 "document_id",
# # #                 str(index),
# # #             )

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[index])

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results

# # #     # --------------------------------------------------
# # #     # Exact-Match Boost
# # #     # --------------------------------------------------

# # #     def exact_match_boost(self, query, scores):
# # #         """
# # #         Boost chunks containing exact numeric identifiers or likely
# # #         entity-name terms found in the query.
# # #         """
# # #         query_tokens = tokenize(query)

# # #         if not query_tokens:
# # #             return scores

# # #         # Numeric terms are useful for jersey numbers, identifiers,
# # #         # dates, and other numeric facts.
# # #         numeric_terms = {
# # #             token
# # #             for token in query_tokens
# # #             if any(character.isdigit() for character in token)
# # #         }

# # #         # Capitalized words are potential entity names.
# # #         capitalized_terms = re.findall(
# # #             r"\b[A-Z][A-Za-z0-9'’-]*\b",
# # #             query,
# # #         )

# # #         entity_terms = {
# # #             token.lower()
# # #             for token in capitalized_terms
# # #             if (
# # #                 token.lower() not in ENTITY_STOPWORDS
# # #                 and len(token) >= 3
# # #             )
# # #         }

# # #         boost_terms = numeric_terms | entity_terms

# # #         if not boost_terms:
# # #             return scores

# # #         boosted = scores.copy()

# # #         for index, chunk in enumerate(self.chunks):
# # #             chunk_tokens = set(
# # #                 tokenize(chunk.get("text", ""))
# # #             )

# # #             matches = boost_terms.intersection(chunk_tokens)

# # #             if matches:
# # #                 # Limit the contribution of matching terms.
# # #                 boosted[index] += (
# # #                     EXACT_MATCH_BOOST
# # #                     * min(len(matches), 3)
# # #                 )

# # #         return boosted

# # #     # --------------------------------------------------
# # #     # Hybrid-Linear Retrieval
# # #     # --------------------------------------------------

# # #     def retrieve_hybrid_linear(
# # #         self,
# # #         query,
# # #         top_k=5,
# # #         alpha=0.5,
# # #     ):
# # #         """
# # #         Combine normalized dense similarity and BM25 scores.

# # #         alpha controls the relative contribution of dense retrieval:
# # #             alpha = 1.0 -> dense only
# # #             alpha = 0.0 -> sparse only
# # #         """
# # #         if top_k <= 0:
# # #             return []

# # #         if not 0.0 <= alpha <= 1.0:
# # #             raise ValueError("alpha must be between 0.0 and 1.0.")

# # #         # Dense retrieval scores.
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True,
# # #         )

# # #         similarities = self.embeddings @ query_vec

# # #         dense_min = np.min(similarities)
# # #         dense_max = np.max(similarities)

# # #         dense_norm = (
# # #             (similarities - dense_min)
# # #             / (dense_max - dense_min + 1e-9)
# # #         )

# # #         # Sparse retrieval scores.
# # #         tokens = tokenize(query)

# # #         sparse_norm = np.zeros(
# # #             len(self.chunks),
# # #             dtype=np.float32,
# # #         )

# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)

# # #             sparse_min = np.min(scores)
# # #             sparse_max = np.max(scores)

# # #             normalized_scores = (
# # #                 (scores - sparse_min)
# # #                 / (sparse_max - sparse_min + 1e-9)
# # #             )

# # #             for corpus_position, chunk_index in enumerate(
# # #                 self.valid_indices
# # #             ):
# # #                 sparse_norm[chunk_index] = normalized_scores[
# # #                     corpus_position
# # #                 ]

# # #         # Weighted combination of dense and sparse scores.
# # #         fused_scores = (
# # #             alpha * dense_norm
# # #             + (1.0 - alpha) * sparse_norm
# # #         )

# # #         # Preserve the existing exact-match heuristic.
# # #         fused_scores = self.exact_match_boost(
# # #             query,
# # #             fused_scores,
# # #         )

# # #         ranked_indices = np.argsort(fused_scores)[::-1]

# # #         results = []
# # #         doc_counts = {}

# # #         for index in ranked_indices:
# # #             index = int(index)

# # #             doc_id = self.metadata[index].get(
# # #                 "document_id",
# # #                 str(index),
# # #             )

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[index])

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results

# # #     # --------------------------------------------------
# # #     # Cross-Encoder Reranking
# # #     # --------------------------------------------------

# # #     def rerank_candidates(self, query, candidates, top_k=5):
# # #         """
# # #         Rerank first-stage retrieval candidates with a cross-encoder.

# # #         Returns passages ordered by cross-encoder score. At most
# # #         MAX_CHUNKS_PER_DOC passages are returned from each document.
# # #         Each returned passage includes a reranker_score field.
# # #         """
# # #         if not candidates or top_k <= 0:
# # #             return []

# # #         if self.reranker is None:
# # #             return candidates[:top_k]

# # #         pairs = [
# # #             (
# # #                 query,
# # #                 str(chunk.get("text", "")),
# # #             )
# # #             for chunk in candidates
# # #         ]

# # #         scores = self.reranker.predict(
# # #             pairs,
# # #             show_progress_bar=False,
# # #             batch_size=RERANK_BATCH_SIZE,
# # #         )

# # #         ranked = sorted(
# # #             zip(scores, candidates),
# # #             key=lambda item: float(item[0]),
# # #             reverse=True,
# # #         )

# # #         selected = []
# # #         doc_counts = {}

# # #         for candidate_index in ranked_indices:
# # #             candidate = candidates[candidate_index]

# # #             # Identify the original document, not the individual chunk.
# # #             doc_id = candidate.get("document_id")

# # #             # Fall back to the chunk ID only if document_id is missing.
# # #             if not doc_id:
# # #               doc_id = candidate.get(
# # #               "chunk_id",
# # #               f"candidate_{candidate_index}"
# # #               )

# # #             # Skip this candidate if the document has reached its limit.
# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #               continue

# # #             candidate_copy = candidate.copy()
# # #             candidate_copy["reranker_score"] = float(scores[candidate_index])

# # #             selected.append(candidate_copy)
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

# # #             if len(selected) >= top_k:
# # #               break

# # #         return results


# # # # --------------------------------------------------
# # # # Reader / Generator Component
# # # # --------------------------------------------------

# # # class DocumentReader:
# # #     def __init__(self, model_name, device):
# # #         self.device = device

# # #         print(
# # #             f"Loading Reader LLM ({model_name}) on {device}..."
# # #         )

# # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# # #         dtype = (
# # #         torch.float16
# # #         if device in ("mps", "cuda")
# # #         else torch.float32
# # #         )

# # #         self.model = AutoModelForCausalLM.from_pretrained(
# # #             model_name,
# # #             torch_dtype=dtype,
# # #         ).to(device)

# # #         self.model.eval()

# # #         print("Reader LLM successfully loaded.")

# # #     def answer_question(self, question, context_chunks=None):
# # #         if context_chunks:
# # #             context_text = "\n\n".join(
# # #                 (
# # #                     f"[Document: {chunk.get('title', 'Doc')}]\n"
# # #                     f"{chunk.get('text', '')}"
# # #                 )
# # #                 for chunk in context_chunks
# # #             )

# # #             question_lower = question.lower()

# # #             short_fact_patterns = (
# # #                 "who ",
# # #                 "what is the name",
# # #                 "which player",
# # #                 "which person",
# # #                 "what number",
# # #                 "how many",
# # #                 "what date",
# # #                 "when did",
# # #                 "what year",
# # #                 "how much",
# # #                 "what was the",
# # #                 "which team",
# # #             )

# # #             is_short_fact = any(
# # #                 pattern in question_lower
# # #                 for pattern in short_fact_patterns
# # #             )

# # #             system_prompt = (
# # #                 "You are a precise, evidence-grounded question-answering "
# # #                 "system. "
# # #                 "Use only facts explicitly supported by the supplied "
# # #                 "context; do not use outside knowledge. "
# # #                 "Identify the exact entity and relation asked about. "
# # #                 "Do not substitute a nearby person, jersey number, team, "
# # #                 "event, tax field, or date. "
# # #                 "Copy names, numbers, identifiers, and dates exactly as "
# # #                 "written in the context. "
# # #                 "For a question asking for a name, number, date, year, "
# # #                 "amount, or short fact, return only that value. "
# # #                 "For a why/how question that requires explanation, answer "
# # #                 "in one concise complete sentence. "
# # #                 "Stop after one complete sentence unless more is essential "
# # #                 "to answer the question. "
# # #                 "If the context supports a partial answer but not every "
# # #                 "requested detail, provide only the supported part. "
# # #                 "Use INSUFFICIENT EVIDENCE only when the context contains "
# # #                 "no reliable evidence for an answer. "
# # #                 "Never invent missing details or explain your reasoning."
# # #             )

# # #             answer_style = (
# # #                 "Return only the requested name, number, date, or short fact."
# # #                 if is_short_fact
# # #                 else "Return a concise answer in at most one complete sentence."
# # #             )

# # #             user_prompt = (
# # #                 "Context passages (each passage is independent; use the "
# # #                 "most relevant evidence):\n"
# # #                 f"{context_text}\n\n"
# # #                 f"Question: {question}\n"
# # #                 f"Answer instructions: {answer_style}\n"
# # #                 "Answer:"
# # #             )

# # #         else:
# # #             system_prompt = (
# # #                 "You are a factual question-answering system. "
# # #                 "Answer concisely using internal knowledge."
# # #             )

# # #             user_prompt = (
# # #                 f"Question: {question}\n"
# # #                 "Concise answer:"
# # #             )

# # #         messages = [
# # #             {
# # #                 "role": "system",
# # #                 "content": system_prompt,
# # #             },
# # #             {
# # #                 "role": "user",
# # #                 "content": user_prompt,
# # #             },
# # #         ]

# # #         prompt_str = self.tokenizer.apply_chat_template(
# # #             messages,
# # #             tokenize=False,
# # #             add_generation_prompt=True,
# # #         )

# # #         inputs = self.tokenizer(
# # #             prompt_str,
# # #             return_tensors="pt",
# # #         ).to(self.device)

# # #         with torch.no_grad():
# # #             outputs = self.model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=96,
# # #                 do_sample=False,
# # #                 pad_token_id=self.tokenizer.eos_token_id,
# # #                 eos_token_id=self.tokenizer.eos_token_id,
# # #             )

# # #         raw_answer = self.tokenizer.decode(
# # #             outputs[0][inputs.input_ids.shape[1]:],
# # #             skip_special_tokens=True,
# # #         )

# # #         return clean_generated_answer(raw_answer)


# # # # --------------------------------------------------
# # # # Main Generation Pipeline
# # # # --------------------------------------------------

# # # def main():
# # #     parser = argparse.ArgumentParser(
# # #         description="RAG Answer Generation"
# # #     )

# # #     parser.add_argument(
# # #         "--model",
# # #         type=str,
# # #         default=READER_MODEL_NAME,
# # #         help=(
# # #             "Hugging Face reader model ID "
# # #             "(verify course release-date and license rules)"
# # #         ),
# # #     )

# # #     parser.add_argument(
# # #         "--mode",
# # #         choices=[
# # #             "hybrid",
# # #             "hybrid_linear",
# # #             "dense",
# # #             "sparse",
# # #             "closed_book",
# # #         ],
# # #         default="hybrid",
# # #         help="Retrieval mode",
# # #     )

# # #     parser.add_argument(
# # #         "--input",
# # #         type=str,
# # #         default=str(DEFAULT_INPUT_FILE),
# # #         help="Path to questions input JSON file",
# # #     )

# # #     parser.add_argument(
# # #         "--output",
# # #         type=str,
# # #         default=None,
# # #         help="Path to output JSON file",
# # #     )

# # #     parser.add_argument(
# # #         "--top_k",
# # #         type=int,
# # #         default=5,
# # #         help="Number of passages supplied to the answer generator",
# # #     )

# # #     parser.add_argument(
# # #         "--rerank",
# # #         action="store_true",
# # #         help=(
# # #             "Rerank the first-stage retrieval candidates using a "
# # #             "cross-encoder before selecting context passages"
# # #         ),
# # #     )

# # #     parser.add_argument(
# # #         "--reranker_model",
# # #         type=str,
# # #         default=DEFAULT_RERANKER_MODEL_NAME,
# # #         help="Hugging Face cross-encoder model used for reranking",
# # #     )

# # #     parser.add_argument(
# # #         "--rerank_candidate_k",
# # #         type=int,
# # #         default=RERANK_CANDIDATE_K,
# # #         help="Number of candidates retrieved before reranking",
# # #     )

# # #     parser.add_argument(
# # #         "--andrewid",
# # #         type=str,
# # #         default=None,
# # #         help=(
# # #             "If provided, include this Andrew ID in the output "
# # #             "for public leaderboard submission"
# # #         ),
# # #     )

# # #     parser.add_argument(
# # #         "--max_questions",
# # #         type=int,
# # #         default=None,
# # #         help="Optional question limit for rapid testing",
# # #     )

# # #     args = parser.parse_args()

# # #     if args.top_k <= 0:
# # #         parser.error("--top_k must be greater than zero.")

# # #     if args.rerank_candidate_k <= 0:
# # #         parser.error("--rerank_candidate_k must be greater than zero.")

# # #     if args.rerank and args.mode == "closed_book":
# # #         parser.error(
# # #             "--rerank cannot be used with --mode closed_book."
# # #         )

# # #     if torch.cuda.is_available():
# # #       device = "cuda"
# # #     elif torch.backends.mps.is_available():
# # #       device = "mps"
# # #     else:
# # #       device = "cpu"

# # #     print(
# # #         f"Executing RAG generation pipeline in [{args.mode}] "
# # #         f"mode on {device}"
# # #     )

# # #     if args.rerank:
# # #         print(
# # #             f"Cross-encoder reranking enabled: "
# # #             f"{args.reranker_model}"
# # #         )
# # #         print(
# # #             f"Candidate passages: {args.rerank_candidate_k}; "
# # #             f"final context passages: {args.top_k}"
# # #         )

# # #     # Use a distinct default output name for reranked runs so that
# # #     # baseline predictions are not overwritten.
# # #     if args.output:
# # #         output_path = Path(args.output)
# # #     else:
# # #         output_suffix = "_reranked" if args.rerank else ""
# # #         output_path = (
# # #             DEFAULT_OUTPUT_DIR
# # #             / f"system_output_{args.mode}{output_suffix}.json"
# # #         )

# # #     output_path.parent.mkdir(
# # #         parents=True,
# # #         exist_ok=True,
# # #     )

# # #     with open(args.input, "r", encoding="utf-8") as file:
# # #         data = json.load(file)

# # #     if args.max_questions is not None:
# # #         data = data[:args.max_questions]

# # #     print(
# # #         f"Loaded {len(data)} questions from {args.input}"
# # #     )

# # #     retriever = None

# # #     if args.mode != "closed_book":
# # #         retriever = DocumentRetriever(
# # #             device=device,
# # #             use_reranker=args.rerank,
# # #             reranker_model_name=args.reranker_model,
# # #         )

# # #     reader = DocumentReader(
# # #         args.model,
# # #         device,
# # #     )

# # #     predictions = {}

# # #     if args.andrewid:
# # #         predictions["andrewid"] = args.andrewid

# # #     print(
# # #         f"\nGenerating answers for {len(data)} questions..."
# # #     )

# # #     for index, item in enumerate(data, start=1):
# # #         question_id = str(item.get("id", index))
# # #         question = item.get("question", "")

# # #         chunks = None

# # #         if args.mode != "closed_book":
# # #             # Retrieve more candidates for the cross-encoder to evaluate.
# # #             retrieval_k = (
# # #                 args.rerank_candidate_k
# # #                 if args.rerank
# # #                 else args.top_k
# # #             )

# # #             if args.mode == "hybrid":
# # #                 chunks = retriever.retrieve_hybrid(
# # #                     question,
# # #                     top_k=retrieval_k,
# # #                 )

# # #             elif args.mode == "hybrid_linear":
# # #                 chunks = retriever.retrieve_hybrid_linear(
# # #                     question,
# # #                     top_k=retrieval_k,
# # #                 )

# # #             elif args.mode == "dense":
# # #                 chunks = retriever.retrieve_dense(
# # #                     question,
# # #                     top_k=retrieval_k,
# # #                 )

# # #             elif args.mode == "sparse":
# # #                 chunks = retriever.retrieve_sparse(
# # #                     question,
# # #                     top_k=retrieval_k,
# # #                 )

# # #             # Select the most relevant passages from the candidates.
# # #             if args.rerank and chunks:
# # #                 chunks = retriever.rerank_candidates(
# # #                     question,
# # #                     chunks,
# # #                     top_k=args.top_k,
# # #                 )

# # #         answer = reader.answer_question(
# # #             question,
# # #             context_chunks=chunks,
# # #         )

# # #         predictions[question_id] = answer

# # #         if index % 25 == 0 or index == len(data):
# # #             print(
# # #                 f"[{index}/{len(data)}] "
# # #                 f"Q: {question[:50]}... -> A: {answer}"
# # #             )

# # #     with open(output_path, "w", encoding="utf-8") as file:
# # #         json.dump(
# # #             predictions,
# # #             file,
# # #             indent=2,
# # #             ensure_ascii=False,
# # #         )

# # #     print(
# # #         f"\nGeneration complete! Saved {len(data)} answers to: "
# # #         f"{output_path}"
# # #     )

# # # import argparse
# # # import json
# # # import re
# # # from pathlib import Path

# # # import numpy as np
# # # import torch
# # # from rank_bm25 import BM25Okapi
# # # from sentence_transformers import CrossEncoder, SentenceTransformer
# # # from transformers import AutoModelForCausalLM, AutoTokenizer


# # # # --------------------------------------------------
# # # # Configuration & Paths
# # # # --------------------------------------------------

# # # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"

# # # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "data.json"
# # # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # # READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
# # # DEFAULT_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# # # RRF_K = 60
# # # MAX_CHUNKS_PER_DOC = 2
# # # RERANK_CANDIDATE_K = 20
# # # RERANK_BATCH_SIZE = 16

# # # ENTITY_STOPWORDS = {
# # #     "who", "what", "when", "where", "why", "how", "which",
# # #     "is", "are", "was", "were", "does", "did", "do", "has",
# # #     "have", "had", "can", "could", "would", "should", "the",
# # #     "a", "an", "in", "on", "at", "for", "from", "of", "to",
# # #     "and", "or", "by", "with", "name", "number", "date", "many",
# # # }

# # # EXACT_MATCH_BOOST = 0.10


# # # # --------------------------------------------------
# # # # BM25 Tokenization
# # # # --------------------------------------------------

# # # def tokenize(text):
# # #     """Tokenize text for BM25 retrieval."""
# # #     return re.findall(
# # #         r"\b[\w]+(?:['’-][\w]+)*\b",
# # #         text.lower(),
# # #     )


# # # # --------------------------------------------------
# # # # Answer Post-processing
# # # # --------------------------------------------------

# # # def clean_generated_answer(text):
# # #     """Remove conversational filler and normalize short answers."""
# # #     if not text:
# # #         return ""

# # #     text = text.strip()

# # #     # Remove markdown formatting and surrounding quotation marks.
# # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # #     text = re.sub(r'^"|"$', "", text).strip()

# # #     # Remove common conversational preambles.
# # #     patterns = [
# # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # #         r"^the answer is[:\s]*",
# # #         r"^the correct answer is[:\s]*",
# # #         r"^sure[,!]?\s*",
# # #         r"^in the (?:provided )?context[,:]?\s*",
# # #         r"^from the (?:provided )?text[,:]?\s*",
# # #     ]

# # #     for pattern in patterns:
# # #         text = re.sub(
# # #             pattern,
# # #             "",
# # #             text,
# # #             flags=re.IGNORECASE,
# # #         ).strip()

# # #     # Rejoin numeric identifiers, e.g. "62. 19. 2" -> "62.19.2".
# # #     for _ in range(3):
# # #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# # #     # Remove a trailing period from short entity-style answers.
# # #     if len(text.split()) <= 5 and text.endswith("."):
# # #         text = text[:-1].strip()

# # #     return text


# # # # --------------------------------------------------
# # # # Retrieval Components
# # # # --------------------------------------------------

# # # class DocumentRetriever:
# # #     def __init__(
# # #         self,
# # #         device,
# # #         use_reranker=False,
# # #         reranker_model_name=DEFAULT_RERANKER_MODEL_NAME,
# # #     ):
# # #         print("Loading chunks and embedding index...")

# # #         self.chunks = []
# # #         with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
# # #             for line in file:
# # #                 if line.strip():
# # #                     self.chunks.append(json.loads(line))

# # #         self.embeddings = np.load(VECTORS_FILE)

# # #         self.metadata = []
# # #         with open(METADATA_FILE, "r", encoding="utf-8") as file:
# # #             for line in file:
# # #                 if line.strip():
# # #                     self.metadata.append(json.loads(line))

# # #         if not (
# # #             len(self.chunks)
# # #             == len(self.embeddings)
# # #             == len(self.metadata)
# # #         ):
# # #             raise ValueError(
# # #                 "Index mismatch: chunks, embeddings, and metadata must "
# # #                 "have the same number of entries. Regenerate the index."
# # #             )

# # #         if len(self.chunks) == 0:
# # #             raise ValueError(
# # #                 "The chunk index is empty. Check the processed corpus."
# # #             )

# # #         print("Loading sentence-transformers embedding model...")
# # #         self.embed_model = SentenceTransformer(
# # #             EMBEDDING_MODEL_NAME,
# # #             device=device,
# # #         )

# # #         print("Building BM25 index...")
# # #         corpus = [
# # #             tokenize(chunk.get("text", ""))
# # #             for chunk in self.chunks
# # #         ]

# # #         self.valid_indices = [
# # #             index
# # #             for index, tokens in enumerate(corpus)
# # #             if tokens
# # #         ]

# # #         valid_corpus = [
# # #             corpus[index]
# # #             for index in self.valid_indices
# # #         ]

# # #         if not valid_corpus:
# # #             raise ValueError(
# # #                 "No non-empty text chunks are available for BM25 indexing."
# # #             )

# # #         self.bm25 = BM25Okapi(valid_corpus)
# # #         self.reranker = None

# # #         if use_reranker:
# # #             print(
# # #                 "Loading cross-encoder reranker "
# # #                 f"({reranker_model_name}) on {device}..."
# # #             )

# # #             self.reranker = CrossEncoder(
# # #                 reranker_model_name,
# # #                 device=device,
# # #             )

# # #         print(
# # #             f"Retriever initialized with {len(self.chunks)} chunks."
# # #         )

# # #     # --------------------------------------------------
# # #     # Shared Document-Deduplication Helper
# # #     # --------------------------------------------------

# # #     def _get_document_id(self, index):
# # #         """
# # #         Get a stable source-document identifier.

# # #         Prefer the document_id stored in chunk metadata. A chunk ID is
# # #         only used as a fallback when document_id is missing.
# # #         """
# # #         chunk = self.chunks[index]
# # #         metadata = self.metadata[index]

# # #         return (
# # #             chunk.get("document_id")
# # #             or metadata.get("document_id")
# # #             or chunk.get("url")
# # #             or metadata.get("url")
# # #             or chunk.get("chunk_id")
# # #             or metadata.get("chunk_id")
# # #             or str(index)
# # #         )

# # #     def _select_unique_documents(self, ranked_indices, top_k):
# # #         """
# # #         Select the highest-ranked chunks while limiting the number of
# # #         chunks returned from any single source document.
# # #         """
# # #         results = []
# # #         doc_counts = {}

# # #         for index in ranked_indices:
# # #             index = int(index)
# # #             doc_id = self._get_document_id(index)

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             results.append(self.chunks[index])
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results

# # #     # --------------------------------------------------
# # #     # Dense Retrieval
# # #     # --------------------------------------------------

# # #     def retrieve_dense(self, query, top_k=5):
# # #         """Retrieve passages using embedding similarity."""
# # #         if top_k <= 0:
# # #             return []

# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True,
# # #         )

# # #         similarities = self.embeddings @ query_vec
# # #         ranked_indices = np.argsort(similarities)[::-1]

# # #         return self._select_unique_documents(
# # #             ranked_indices,
# # #             top_k,
# # #         )

# # #     # --------------------------------------------------
# # #     # Sparse Retrieval
# # #     # --------------------------------------------------

# # #     def retrieve_sparse(self, query, top_k=5):
# # #         """Retrieve passages using BM25."""
# # #         if top_k <= 0:
# # #             return []

# # #         tokens = tokenize(query)

# # #         if not tokens:
# # #             return []

# # #         scores = self.bm25.get_scores(tokens)
# # #         ranked_positions = np.argsort(scores)[::-1]

# # #         ranked_indices = [
# # #             self.valid_indices[int(position)]
# # #             for position in ranked_positions
# # #         ]

# # #         return self._select_unique_documents(
# # #             ranked_indices,
# # #             top_k,
# # #         )

# # #     # --------------------------------------------------
# # #     # Hybrid Retrieval: Reciprocal Rank Fusion
# # #     # --------------------------------------------------

# # #     def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
# # #         """Combine dense and sparse rankings using RRF."""
# # #         if top_k <= 0:
# # #             return []

# # #         # Dense ranking.
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True,
# # #         )

# # #         similarities = self.embeddings @ query_vec

# # #         dense_ranked = np.argsort(similarities)[::-1][:candidate_k]

# # #         # Sparse ranking.
# # #         tokens = tokenize(query)
# # #         sparse_ranked = []

# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)
# # #             sparse_positions = np.argsort(scores)[::-1][:candidate_k]

# # #             sparse_ranked = [
# # #                 self.valid_indices[int(position)]
# # #                 for position in sparse_positions
# # #             ]

# # #         # Reciprocal Rank Fusion.
# # #         rrf_scores = {}

# # #         for rank, index in enumerate(dense_ranked, start=1):
# # #             index = int(index)
# # #             rrf_scores[index] = (
# # #                 rrf_scores.get(index, 0.0)
# # #                 + 1.0 / (RRF_K + rank)
# # #             )

# # #         for rank, index in enumerate(sparse_ranked, start=1):
# # #             rrf_scores[index] = (
# # #                 rrf_scores.get(index, 0.0)
# # #                 + 1.0 / (RRF_K + rank)
# # #             )

# # #         ranked_indices = sorted(
# # #             rrf_scores.keys(),
# # #             key=lambda index: rrf_scores[index],
# # #             reverse=True,
# # #         )

# # #         return self._select_unique_documents(
# # #             ranked_indices,
# # #             top_k,
# # #         )

# # #     # --------------------------------------------------
# # #     # Exact-Match Boost
# # #     # --------------------------------------------------

# # #     def exact_match_boost(self, query, scores):
# # #         """
# # #         Boost chunks containing exact numeric identifiers or likely
# # #         entity-name terms found in the query.
# # #         """
# # #         query_tokens = tokenize(query)

# # #         if not query_tokens:
# # #             return scores

# # #         numeric_terms = {
# # #             token
# # #             for token in query_tokens
# # #             if any(character.isdigit() for character in token)
# # #         }

# # #         capitalized_terms = re.findall(
# # #             r"\b[A-Z][A-Za-z0-9'’-]*\b",
# # #             query,
# # #         )

# # #         entity_terms = {
# # #             token.lower()
# # #             for token in capitalized_terms
# # #             if (
# # #                 token.lower() not in ENTITY_STOPWORDS
# # #                 and len(token) >= 3
# # #             )
# # #         }

# # #         boost_terms = numeric_terms | entity_terms

# # #         if not boost_terms:
# # #             return scores

# # #         boosted = scores.copy()

# # #         for index, chunk in enumerate(self.chunks):
# # #             chunk_tokens = set(
# # #                 tokenize(chunk.get("text", ""))
# # #             )

# # #             matches = boost_terms.intersection(chunk_tokens)

# # #             if matches:
# # #                 boosted[index] += (
# # #                     EXACT_MATCH_BOOST
# # #                     * min(len(matches), 3)
# # #                 )

# # #         return boosted

# # #     # --------------------------------------------------
# # #     # Hybrid-Linear Retrieval
# # #     # --------------------------------------------------

# # #     def retrieve_hybrid_linear(
# # #         self,
# # #         query,
# # #         top_k=5,
# # #         alpha=0.5,
# # #     ):
# # #         """
# # #         Combine normalized dense similarity and BM25 scores.

# # #         alpha = 1.0 -> dense only
# # #         alpha = 0.0 -> sparse only
# # #         """
# # #         if top_k <= 0:
# # #             return []

# # #         if not 0.0 <= alpha <= 1.0:
# # #             raise ValueError("alpha must be between 0.0 and 1.0.")

# # #         # Dense retrieval scores.
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True,
# # #         )

# # #         similarities = self.embeddings @ query_vec

# # #         dense_min = np.min(similarities)
# # #         dense_max = np.max(similarities)

# # #         dense_norm = (
# # #             (similarities - dense_min)
# # #             / (dense_max - dense_min + 1e-9)
# # #         )

# # #         # Sparse retrieval scores.
# # #         tokens = tokenize(query)

# # #         sparse_norm = np.zeros(
# # #             len(self.chunks),
# # #             dtype=np.float32,
# # #         )

# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)

# # #             sparse_min = np.min(scores)
# # #             sparse_max = np.max(scores)

# # #             normalized_scores = (
# # #                 (scores - sparse_min)
# # #                 / (sparse_max - sparse_min + 1e-9)
# # #             )

# # #             for corpus_position, chunk_index in enumerate(
# # #                 self.valid_indices
# # #             ):
# # #                 sparse_norm[chunk_index] = normalized_scores[
# # #                     corpus_position
# # #                 ]

# # #         # Weighted combination of dense and sparse scores.
# # #         fused_scores = (
# # #             alpha * dense_norm
# # #             + (1.0 - alpha) * sparse_norm
# # #         )

# # #         # Preserve the existing exact-match heuristic.
# # #         fused_scores = self.exact_match_boost(
# # #             query,
# # #             fused_scores,
# # #         )

# # #         ranked_indices = np.argsort(fused_scores)[::-1]

# # #         return self._select_unique_documents(
# # #             ranked_indices,
# # #             top_k,
# # #         )

# # #     # --------------------------------------------------
# # #     # Cross-Encoder Reranking
# # #     # --------------------------------------------------

# # #     def rerank_candidates(self, query, candidates, top_k=5):
# # #         """
# # #         Rerank first-stage retrieval candidates with a cross-encoder.

# # #         Returns the highest-scoring passages, limiting each document
# # #         to MAX_CHUNKS_PER_DOC chunks. Each returned passage includes
# # #         its reranker_score.
# # #         """
# # #         if not candidates or top_k <= 0:
# # #             return []

# # #         if self.reranker is None:
# # #             return candidates[:top_k]

# # #         pairs = [
# # #             (
# # #                 query,
# # #                 str(candidate.get("text", "")),
# # #             )
# # #             for candidate in candidates
# # #         ]

# # #         scores = self.reranker.predict(
# # #             pairs,
# # #             show_progress_bar=False,
# # #             batch_size=RERANK_BATCH_SIZE,
# # #         )

# # #         # Rank the actual (score, candidate) pairs.
# # #         ranked = sorted(
# # #             zip(scores, candidates),
# # #             key=lambda item: float(item[0]),
# # #             reverse=True,
# # #         )

# # #         selected = []
# # #         doc_counts = {}

# # #         for score, candidate in ranked:
# # #             # document_id identifies the source document shared by
# # #             # multiple chunks, unlike chunk_id.
# # #             doc_id = (
# # #                 candidate.get("document_id")
# # #                 or candidate.get("url")
# # #                 or candidate.get("chunk_id")
# # #                 or f"candidate_{len(selected)}"
# # #             )

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             candidate_copy = candidate.copy()
# # #             candidate_copy["reranker_score"] = float(score)

# # #             selected.append(candidate_copy)
# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

# # #             if len(selected) >= top_k:
# # #                 break

# # #         return selected


# # # # --------------------------------------------------
# # # # Reader / Generator Component
# # # # --------------------------------------------------

# # # class DocumentReader:
# # #     def __init__(self, model_name, device):
# # #         self.device = device

# # #         print(
# # #             f"Loading Reader LLM ({model_name}) on {device}..."
# # #         )

# # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# # #         dtype = (
# # #             torch.float16
# # #             if device in ("mps", "cuda")
# # #             else torch.float32
# # #         )

# # #         self.model = AutoModelForCausalLM.from_pretrained(
# # #             model_name,
# # #             torch_dtype=dtype,
# # #         ).to(device)

# # #         self.model.eval()

# # #         print("Reader LLM successfully loaded.")

# # #     def answer_question(self, question, context_chunks=None):
# # #         if context_chunks:
# # #             context_text = "\n\n".join(
# # #                 (
# # #                     f"[Document: {chunk.get('title', 'Doc')}]\n"
# # #                     f"{chunk.get('text', '')}"
# # #                 )
# # #                 for chunk in context_chunks
# # #             )

# # #             question_lower = question.lower()

# # #             short_fact_patterns = (
# # #                 "who ",
# # #                 "what is the name",
# # #                 "which player",
# # #                 "which person",
# # #                 "what number",
# # #                 "how many",
# # #                 "what date",
# # #                 "when did",
# # #                 "what year",
# # #                 "how much",
# # #                 "what was the",
# # #                 "which team",
# # #             )

# # #             is_short_fact = any(
# # #                 pattern in question_lower
# # #                 for pattern in short_fact_patterns
# # #             )

# # #             system_prompt = (
# # #                 "You are a precise, evidence-grounded question-answering "
# # #                 "system. "
# # #                 "Use only facts explicitly supported by the supplied "
# # #                 "context; do not use outside knowledge. "
# # #                 "Identify the exact entity and relation asked about. "
# # #                 "Do not substitute a nearby person, jersey number, team, "
# # #                 "event, tax field, or date. "
# # #                 "Copy names, numbers, identifiers, and dates exactly as "
# # #                 "written in the context. "
# # #                 "For a question asking for a name, number, date, year, "
# # #                 "amount, or short fact, return only that value. "
# # #                 "For a why/how question that requires explanation, answer "
# # #                 "in one concise complete sentence. "
# # #                 "Stop after one complete sentence unless more is essential "
# # #                 "to answer the question. "
# # #                 "If the context supports a partial answer but not every "
# # #                 "requested detail, provide only the supported part. "
# # #                 "Use INSUFFICIENT EVIDENCE only when the context contains "
# # #                 "no reliable evidence for an answer. "
# # #                 "Never invent missing details or explain your reasoning."
# # #             )

# # #             answer_style = (
# # #                 "Return only the requested name, number, date, or short fact."
# # #                 if is_short_fact
# # #                 else "Return a concise answer in at most one complete sentence."
# # #             )

# # #             user_prompt = (
# # #                 "Context passages (each passage is independent; use the "
# # #                 "most relevant evidence):\n"
# # #                 f"{context_text}\n\n"
# # #                 f"Question: {question}\n"
# # #                 f"Answer instructions: {answer_style}\n"
# # #                 "Answer:"
# # #             )

# # #         else:
# # #             system_prompt = (
# # #                 "You are a factual question-answering system. "
# # #                 "Answer concisely using internal knowledge."
# # #             )

# # #             user_prompt = (
# # #                 f"Question: {question}\n"
# # #                 "Concise answer:"
# # #             )

# # #         messages = [
# # #             {
# # #                 "role": "system",
# # #                 "content": system_prompt,
# # #             },
# # #             {
# # #                 "role": "user",
# # #                 "content": user_prompt,
# # #             },
# # #         ]

# # #         prompt_str = self.tokenizer.apply_chat_template(
# # #             messages,
# # #             tokenize=False,
# # #             add_generation_prompt=True,
# # #         )

# # #         inputs = self.tokenizer(
# # #             prompt_str,
# # #             return_tensors="pt",
# # #         ).to(self.device)

# # #         with torch.no_grad():
# # #             outputs = self.model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=96,
# # #                 do_sample=False,
# # #                 pad_token_id=self.tokenizer.eos_token_id,
# # #                 eos_token_id=self.tokenizer.eos_token_id,
# # #             )

# # #         raw_answer = self.tokenizer.decode(
# # #             outputs[0][inputs.input_ids.shape[1]:],
# # #             skip_special_tokens=True,
# # #         )

# # #         return clean_generated_answer(raw_answer)


# # # # --------------------------------------------------
# # # # Main Generation Pipeline
# # # # --------------------------------------------------

# # # def main():
# # #     parser = argparse.ArgumentParser(
# # #         description="RAG Answer Generation"
# # #     )

# # #     parser.add_argument(
# # #         "--model",
# # #         type=str,
# # #         default=READER_MODEL_NAME,
# # #         help=(
# # #             "Hugging Face reader model ID "
# # #             "(verify course release-date and license rules)"
# # #         ),
# # #     )

# # #     parser.add_argument(
# # #         "--mode",
# # #         choices=[
# # #             "hybrid",
# # #             "hybrid_linear",
# # #             "dense",
# # #             "sparse",
# # #             "closed_book",
# # #         ],
# # #         default="hybrid",
# # #         help="Retrieval mode",
# # #     )

# # #     parser.add_argument(
# # #         "--input",
# # #         type=str,
# # #         default=str(DEFAULT_INPUT_FILE),
# # #         help="Path to questions input JSON file",
# # #     )

# # #     parser.add_argument(
# # #         "--output",
# # #         type=str,
# # #         default=None,
# # #         help="Path to output JSON file",
# # #     )

# # #     parser.add_argument(
# # #         "--top_k",
# # #         type=int,
# # #         default=5,
# # #         help="Number of passages supplied to the answer generator",
# # #     )

# # #     parser.add_argument(
# # #         "--rerank",
# # #         action="store_true",
# # #         help=(
# # #             "Rerank the first-stage retrieval candidates using a "
# # #             "cross-encoder before selecting context passages"
# # #         ),
# # #     )

# # #     parser.add_argument(
# # #         "--reranker_model",
# # #         type=str,
# # #         default=DEFAULT_RERANKER_MODEL_NAME,
# # #         help="Hugging Face cross-encoder model used for reranking",
# # #     )

# # #     parser.add_argument(
# # #         "--rerank_candidate_k",
# # #         type=int,
# # #         default=RERANK_CANDIDATE_K,
# # #         help="Number of candidates retrieved before reranking",
# # #     )

# # #     parser.add_argument(
# # #         "--andrewid",
# # #         type=str,
# # #         default=None,
# # #         help=(
# # #             "If provided, include this Andrew ID in the output "
# # #             "for public leaderboard submission"
# # #         ),
# # #     )

# # #     parser.add_argument(
# # #         "--max_questions",
# # #         type=int,
# # #         default=None,
# # #         help="Optional question limit for rapid testing",
# # #     )

# # #     args = parser.parse_args()

# # #     if args.top_k <= 0:
# # #         parser.error("--top_k must be greater than zero.")

# # #     if args.rerank_candidate_k <= 0:
# # #         parser.error("--rerank_candidate_k must be greater than zero.")

# # #     if args.max_questions is not None and args.max_questions <= 0:
# # #         parser.error("--max_questions must be greater than zero.")

# # #     if args.rerank and args.mode == "closed_book":
# # #         parser.error(
# # #             "--rerank cannot be used with --mode closed_book."
# # #         )

# # #     if torch.cuda.is_available():
# # #         device = "cuda"
# # #     elif torch.backends.mps.is_available():
# # #         device = "mps"
# # #     else:
# # #         device = "cpu"

# # #     print(
# # #         f"Executing RAG generation pipeline in [{args.mode}] "
# # #         f"mode on {device}"
# # #     )

# # #     if args.rerank:
# # #         print(
# # #             f"Cross-encoder reranking enabled: "
# # #             f"{args.reranker_model}"
# # #         )
# # #         print(
# # #             f"Candidate passages: {args.rerank_candidate_k}; "
# # #             f"final context passages: {args.top_k}"
# # #         )

# # #     # Use a distinct output filename for reranked runs.
# # #     if args.output:
# # #         output_path = Path(args.output)
# # #     else:
# # #         output_suffix = "_reranked" if args.rerank else ""
# # #         output_path = (
# # #             DEFAULT_OUTPUT_DIR
# # #             / f"system_output_{args.mode}{output_suffix}.json"
# # #         )

# # #     output_path.parent.mkdir(
# # #         parents=True,
# # #         exist_ok=True,
# # #     )

# # #     with open(args.input, "r", encoding="utf-8") as file:
# # #         data = json.load(file)

# # #     if args.max_questions is not None:
# # #         data = data[:args.max_questions]

# # #     print(
# # #         f"Loaded {len(data)} questions from {args.input}"
# # #     )

# # #     retriever = None

# # #     if args.mode != "closed_book":
# # #         retriever = DocumentRetriever(
# # #             device=device,
# # #             use_reranker=args.rerank,
# # #             reranker_model_name=args.reranker_model,
# # #         )

# # #     reader = DocumentReader(
# # #         args.model,
# # #         device,
# # #     )

# # #     predictions = {}

# # #     if args.andrewid:
# # #         predictions["andrewid"] = args.andrewid

# # #     print(
# # #         f"\nGenerating answers for {len(data)} questions..."
# # #     )

# # #     for index, item in enumerate(data, start=1):
# # #         question_id = str(item.get("id", index))
# # #         question = item.get("question", "")

# # #         chunks = None

# # #         if args.mode != "closed_book":
# # #             retrieval_k = (
# # #                 args.rerank_candidate_k
# # #                 if args.rerank
# # #                 else args.top_k
# # #             )

# # #             if args.mode == "hybrid":
# # #                 chunks = retriever.retrieve_hybrid(
# # #                     question,
# # #                     top_k=retrieval_k,
# # #                 )

# # #             elif args.mode == "hybrid_linear":
# # #                 chunks = retriever.retrieve_hybrid_linear(
# # #                     question,
# # #                     top_k=retrieval_k,
# # #                 )

# # #             elif args.mode == "dense":
# # #                 chunks = retriever.retrieve_dense(
# # #                     question,
# # #                     top_k=retrieval_k,
# # #                 )

# # #             elif args.mode == "sparse":
# # #                 chunks = retriever.retrieve_sparse(
# # #                     question,
# # #                     top_k=retrieval_k,
# # #                 )

# # #             if args.rerank and chunks:
# # #                 chunks = retriever.rerank_candidates(
# # #                     question,
# # #                     chunks,
# # #                     top_k=args.top_k,
# # #                 )

# # #         answer = reader.answer_question(
# # #             question,
# # #             context_chunks=chunks,
# # #         )

# # #         predictions[question_id] = answer

# # #         if index % 25 == 0 or index == len(data):
# # #             print(
# # #                 f"[{index}/{len(data)}] "
# # #                 f"Q: {question[:50]}... -> A: {answer}"
# # #             )

# # #     with open(output_path, "w", encoding="utf-8") as file:
# # #         json.dump(
# # #             predictions,
# # #             file,
# # #             indent=2,
# # #             ensure_ascii=False,
# # #         )

# # #     print(
# # #         f"\nGeneration complete! Saved {len(data)} answers to: "
# # #         f"{output_path}"
# # #     )


# # # if __name__ == "__main__":
# # #     main()
# # # # if __name__ == "__main__":
# # # #     main()


# # #ablation 1
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


# --------------------------------------------------
# Configuration & Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"
DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "private_data.json"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

RRF_K = 60
MAX_CHUNKS_PER_DOC = 2


# --------------------------------------------------
# BM25 Tokenization
# --------------------------------------------------

def tokenize(text):
    return re.findall(
        r"\b[\w]+(?:['’-][\w]+)*\b",
        text.lower()
    )


# --------------------------------------------------
# Post-processing to ensure concise answers for SQuAD F1
# --------------------------------------------------

def clean_generated_answer(text):
    """Strip conversational filler phrases to maximize token precision and F1."""
    if not text:
        return ""

    text = text.strip()

    # Remove markdown formatting
    text = re.sub(r"^\*+|\*+$", "", text).strip()
    text = re.sub(r'^"|"$', "", text).strip()

    # Remove common conversational preambles
    patterns = [
        r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
        r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
        r"^the answer is[:\s]*",
        r"^the correct answer is[:\s]*",
        r"^sure[,!]?\s*",
        r"^in the (?:provided )?context[,:]?\s*",
        r"^from the (?:provided )?text[,:]?\s*",
    ]

    for pat in patterns:
        text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()

    # Rejoin numbers with dots (e.g. accession numbers like "62. 19. 2" -> "62.19.2")
    for _ in range(3):
        text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

    # Remove trailing period if it is a short phrase/entity
    if len(text.split()) <= 5 and text.endswith("."):
        text = text[:-1].strip()

    return text


# --------------------------------------------------
# Retrieval Components
# --------------------------------------------------

class DocumentRetriever:
    def __init__(self, device):
        print("Loading chunks and embedding index...")

        self.chunks = []
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))

        self.embeddings = np.load(VECTORS_FILE)

        self.metadata = []
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.metadata.append(json.loads(line))

        if not (
            len(self.chunks) == len(self.embeddings) == len(self.metadata)
        ):
            raise ValueError(
                "Index mismatch: chunks, embeddings, and metadata must have "
                "the same number of entries. Regenerate the index."
            )

        print("Loading sentence-transformers embedding model...")

        # Explicitly place the embedding model on the selected device.
        self.embed_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=device
        )

        print("Building BM25 index...")
        corpus = [tokenize(c["text"]) for c in self.chunks]
        self.valid_indices = [
            i for i, tokens in enumerate(corpus) if tokens
        ]
        valid_corpus = [corpus[i] for i in self.valid_indices]
        self.bm25 = BM25Okapi(valid_corpus)

        print(f"Retriever initialized with {len(self.chunks)} chunks.")

    def retrieve_dense(self, query, top_k=5):
        query_vec = self.embed_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        sims = self.embeddings @ query_vec
        ranked_indices = np.argsort(sims)[::-1]

        results = []
        doc_counts = {}

        for idx in ranked_indices:
            idx = int(idx)
            doc_id = self.metadata[idx].get("document_id", str(idx))

            if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
                continue

            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            results.append(self.chunks[idx])

            if len(results) >= top_k:
                break

        return results

    def retrieve_sparse(self, query, top_k=5):
        tokens = tokenize(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        ranked_positions = np.argsort(scores)[::-1]

        results = []
        doc_counts = {}

        for pos in ranked_positions:
            idx = self.valid_indices[int(pos)]
            doc_id = self.metadata[idx].get("document_id", str(idx))

            if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
                continue

            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            results.append(self.chunks[idx])

            if len(results) >= top_k:
                break

        return results

    def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
        # Dense ranking
        query_vec = self.embed_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        sims = self.embeddings @ query_vec
        dense_ranked = np.argsort(sims)[::-1][:candidate_k]

        # Sparse ranking
        tokens = tokenize(query)
        sparse_ranked = []

        if tokens:
            scores = self.bm25.get_scores(tokens)
            sparse_positions = np.argsort(scores)[::-1][:candidate_k]

            sparse_ranked = [
                self.valid_indices[int(pos)]
                for pos in sparse_positions
            ]

        # Reciprocal Rank Fusion
        rrf_scores = {}

        for rank, idx in enumerate(dense_ranked, start=1):
            idx = int(idx)
            rrf_scores[idx] = (
                rrf_scores.get(idx, 0.0)
                + 1.0 / (RRF_K + rank)
            )

        for rank, idx in enumerate(sparse_ranked, start=1):
            rrf_scores[idx] = (
                rrf_scores.get(idx, 0.0)
                + 1.0 / (RRF_K + rank)
            )

        ranked_indices = sorted(
            rrf_scores.keys(),
            key=lambda i: rrf_scores[i],
            reverse=True
        )

        results = []
        doc_counts = {}

        for idx in ranked_indices:
            doc_id = self.metadata[idx].get("document_id", str(idx))

            if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
                continue

            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            results.append(self.chunks[idx])

            if len(results) >= top_k:
                break

        return results

    def retrieve_hybrid_linear(self, query, top_k=5, alpha=0.5):
        # Dense ranking
        query_vec = self.embed_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        sims = self.embeddings @ query_vec

        d_min, d_max = np.min(sims), np.max(sims)
        dense_norm = (sims - d_min) / (d_max - d_min + 1e-9)

        # Sparse ranking
        tokens = tokenize(query)
        sparse_norm = np.zeros(
            len(self.chunks),
            dtype=np.float32
        )

        if tokens:
            scores = self.bm25.get_scores(tokens)

            s_min, s_max = np.min(scores), np.max(scores)
            norm_scores = (
                (scores - s_min) / (s_max - s_min + 1e-9)
            )

            for c_idx, pos in enumerate(self.valid_indices):
                sparse_norm[pos] = norm_scores[c_idx]

        # Linear score fusion
        fused_scores = (
            alpha * dense_norm
            + (1.0 - alpha) * sparse_norm
        )

        ranked_indices = np.argsort(fused_scores)[::-1]

        results = []
        doc_counts = {}

        for idx in ranked_indices:
            idx = int(idx)
            doc_id = self.metadata[idx].get("document_id", str(idx))

            if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
                continue

            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            results.append(self.chunks[idx])

            if len(results) >= top_k:
                break

        return results


# --------------------------------------------------
# Reader / Generator Component
# --------------------------------------------------

class DocumentReader:
    def __init__(self, model_name, device):
        self.device = device

        print(f"Loading Reader LLM ({model_name}) on {device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if device in ("cuda", "mps"):
            dtype = torch.float16
        else:
            dtype = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype
        ).to(device)

        self.model.eval()
        print("Reader LLM successfully loaded.")

    def answer_question(self, question, context_chunks=None):
        if context_chunks:
            context_text = "\n\n".join(
                f"[Document: {c.get('title', 'Doc')}]\n{c['text']}"
                for c in context_chunks
            )

            system_prompt = (
                "You are a precise, evidence-grounded question-answering system. "
                "Use only facts explicitly supported by the supplied context. "
                "Identify the exact entity and relation asked about; do not "
                "substitute a nearby person, jersey number, team, event, or date. "
                "Copy names, numbers, dates, identifiers, and amounts exactly "
                "as written in the context. "
                "For a question asking for a name, number, date, or short fact, "
                "return only that value. For a why/how question, use one concise "
                "sentence. Stop after one complete sentence unless more is "
                "essential to answer the question. "
                "If the context does not establish the answer, give the best "
                "supported partial answer. Use INSUFFICIENT EVIDENCE only when "
                "no reliable answer can be derived from the context. "
                "Do not use outside knowledge or invent missing details."
            )

            user_prompt = (
                "Context passages:\n"
                f"{context_text}\n\n"
                f"Question: {question}\n"
                "Answer:"
            )

        else:
            system_prompt = (
                "You are a factual question-answering system. "
                "Answer concisely using internal knowledge."
            )
            user_prompt = f"Question: {question}\nConcise answer:"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        prompt_str = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            prompt_str,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

        raw_answer = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )

        return clean_generated_answer(raw_answer)


# --------------------------------------------------
# Main Generation Pipeline
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="RAG Answer Generation"
    )

    parser.add_argument(
        "--model",
        type=str,
        default=READER_MODEL_NAME,
        help="Hugging Face reader model ID (verify course release-date and license rules)"
    )

    parser.add_argument(
        "--mode",
        "--context_type",
        dest="mode",
        choices=[
            "hybrid",
            "hybrid_linear",
            "dense",
            "sparse",
            "closed_book"
        ],
        default="hybrid_linear",
        help="Retrieval/context type: hybrid, hybrid_linear, dense, sparse, or closed_book"
    )

    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_INPUT_FILE),
        help="Path to questions input JSON file"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output JSON file"
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of retrieved chunks to provide as context"
    )

    parser.add_argument(
        "--andrewid",
        type=str,
        default=None,
        help="If provided, output formatted for public leaderboard submission"
    )

    parser.add_argument(
        "--max_questions",
        type=int,
        default=None,
        help="Optional limit for rapid testing"
    )

    args = parser.parse_args()

    # Prefer CUDA, then Apple Silicon MPS, then CPU.
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(
        f"Executing RAG generation pipeline in [{args.mode}] mode "
        f"on {device}"
    )

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Use a distinct output name for the first baseline experiment.
    output_path = (
        Path(args.output)
        if args.output
        else DEFAULT_OUTPUT_DIR / "leaderboard_1.json"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.max_questions is not None:
        data = data[:args.max_questions]

    print(f"Loaded {len(data)} questions from {args.input}")

    retriever = None

    if args.mode != "closed_book":
        retriever = DocumentRetriever(device)

    reader = DocumentReader(args.model, device)

    predictions = {}

    if args.andrewid:
        predictions["andrewid"] = args.andrewid

    print(f"\nGenerating answers for {len(data)} questions...")

    for idx, item in enumerate(data, start=1):
        q_id = str(item.get("id", idx))
        question = item.get("question", "")

        chunks = None

        if args.mode == "hybrid":
            chunks = retriever.retrieve_hybrid(
                question,
                top_k=args.top_k
            )

        elif args.mode == "hybrid_linear":
            chunks = retriever.retrieve_hybrid_linear(
                question,
                top_k=args.top_k
            )

        elif args.mode == "dense":
            chunks = retriever.retrieve_dense(
                question,
                top_k=args.top_k
            )

        elif args.mode == "sparse":
            chunks = retriever.retrieve_sparse(
                question,
                top_k=args.top_k
            )

        answer = reader.answer_question(
            question,
            context_chunks=chunks
        )

        predictions[q_id] = answer

        if idx % 25 == 0 or idx == len(data):
            print(
                f"[{idx}/{len(data)}] "
                f"Q: {question[:50]}... -> A: {answer}"
            )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            predictions,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nGeneration complete! Saved {len(data)} answers to: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()

# # #ablation 2
# # # import argparse
# # # import json
# # # import re
# # # from pathlib import Path

# # # import numpy as np
# # # import torch
# # # from rank_bm25 import BM25Okapi
# # # from sentence_transformers import SentenceTransformer
# # # from transformers import AutoModelForCausalLM, AutoTokenizer


# # # # --------------------------------------------------
# # # # Configuration & Paths
# # # # --------------------------------------------------

# # # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"
# # # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "private_data.json"
# # # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # # READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# # # RRF_K = 60
# # # MAX_CHUNKS_PER_DOC = 2


# # # # --------------------------------------------------
# # # # BM25 Tokenization
# # # # --------------------------------------------------

# # # def tokenize(text):
# # #     return re.findall(
# # #         r"\b[\w]+(?:['’-][\w]+)*\b",
# # #         text.lower()
# # #     )


# # # # --------------------------------------------------
# # # # Answer Cleaning
# # # # --------------------------------------------------

# # # def clean_generated_answer(text):
# # #     """Remove common conversational filler and normalize short answers."""
# # #     if not text:
# # #         return ""

# # #     text = text.strip()

# # #     # Remove markdown formatting and surrounding quotation marks.
# # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # #     text = re.sub(r'^"|"$', "", text).strip()

# # #     # Remove common conversational preambles.
# # #     patterns = [
# # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # #         r"^the answer is[:\s]*",
# # #         r"^the correct answer is[:\s]*",
# # #         r"^sure[,!]?\s*",
# # #         r"^in the (?:provided )?context[,:]?\s*",
# # #         r"^from the (?:provided )?text[,:]?\s*",
# # #     ]

# # #     for pattern in patterns:
# # #         text = re.sub(
# # #             pattern,
# # #             "",
# # #             text,
# # #             flags=re.IGNORECASE
# # #         ).strip()

# # #     # Rejoin numbers split by spaces, e.g. "62. 19. 2" -> "62.19.2".
# # #     for _ in range(3):
# # #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# # #     # Remove trailing periods from short entity/fact answers.
# # #     if len(text.split()) <= 5 and text.endswith("."):
# # #         text = text[:-1].strip()

# # #     return text


# # # # --------------------------------------------------
# # # # Retrieval Components
# # # # --------------------------------------------------

# # # class DocumentRetriever:
# # #     def __init__(self, device):
# # #         print("Loading chunks and embedding index...")

# # #         self.chunks = []

# # #         with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
# # #             for line in f:
# # #                 if line.strip():
# # #                     self.chunks.append(json.loads(line))

# # #         self.embeddings = np.load(VECTORS_FILE)

# # #         self.metadata = []

# # #         with open(METADATA_FILE, "r", encoding="utf-8") as f:
# # #             for line in f:
# # #                 if line.strip():
# # #                     self.metadata.append(json.loads(line))

# # #         if not (
# # #             len(self.chunks) == len(self.embeddings) == len(self.metadata)
# # #         ):
# # #             raise ValueError(
# # #                 "Index mismatch: chunks, embeddings, and metadata must have "
# # #                 "the same number of entries. Regenerate the index."
# # #             )

# # #         print("Loading sentence-transformers embedding model...")

# # #         self.embed_model = SentenceTransformer(
# # #             EMBEDDING_MODEL_NAME,
# # #             device=device
# # #         )

# # #         print("Building BM25 index...")

# # #         corpus = [tokenize(chunk["text"]) for chunk in self.chunks]

# # #         self.valid_indices = [
# # #             i for i, tokens in enumerate(corpus) if tokens
# # #         ]

# # #         valid_corpus = [
# # #             corpus[i] for i in self.valid_indices
# # #         ]

# # #         self.bm25 = BM25Okapi(valid_corpus)

# # #         print(
# # #             f"Retriever initialized with {len(self.chunks)} chunks."
# # #         )

# # #     def retrieve_dense(self, query, top_k=5):
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )

# # #         similarities = self.embeddings @ query_vec
# # #         ranked_indices = np.argsort(similarities)[::-1]

# # #         results = []
# # #         doc_counts = {}

# # #         for idx in ranked_indices:
# # #             idx = int(idx)
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results

# # #     def retrieve_sparse(self, query, top_k=5):
# # #         tokens = tokenize(query)

# # #         if not tokens:
# # #             return []

# # #         scores = self.bm25.get_scores(tokens)
# # #         ranked_positions = np.argsort(scores)[::-1]

# # #         results = []
# # #         doc_counts = {}

# # #         for pos in ranked_positions:
# # #             idx = self.valid_indices[int(pos)]
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results

# # #     def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
# # #         # Dense retrieval.
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )

# # #         similarities = self.embeddings @ query_vec
# # #         dense_ranked = np.argsort(similarities)[::-1][:candidate_k]

# # #         # Sparse retrieval.
# # #         tokens = tokenize(query)
# # #         sparse_ranked = []

# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)
# # #             sparse_positions = np.argsort(scores)[::-1][:candidate_k]

# # #             sparse_ranked = [
# # #                 self.valid_indices[int(pos)]
# # #                 for pos in sparse_positions
# # #             ]

# # #         # Reciprocal Rank Fusion.
# # #         rrf_scores = {}

# # #         for rank, idx in enumerate(dense_ranked, start=1):
# # #             idx = int(idx)
# # #             rrf_scores[idx] = (
# # #                 rrf_scores.get(idx, 0.0)
# # #                 + 1.0 / (RRF_K + rank)
# # #             )

# # #         for rank, idx in enumerate(sparse_ranked, start=1):
# # #             rrf_scores[idx] = (
# # #                 rrf_scores.get(idx, 0.0)
# # #                 + 1.0 / (RRF_K + rank)
# # #             )

# # #         ranked_indices = sorted(
# # #             rrf_scores.keys(),
# # #             key=lambda i: rrf_scores[i],
# # #             reverse=True
# # #         )

# # #         results = []
# # #         doc_counts = {}

# # #         for idx in ranked_indices:
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results

# # #     def retrieve_hybrid_linear(self, query, top_k=5, alpha=0.5):
# # #         # Dense retrieval.
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )

# # #         similarities = self.embeddings @ query_vec

# # #         dense_min = np.min(similarities)
# # #         dense_max = np.max(similarities)

# # #         dense_norm = (
# # #             (similarities - dense_min)
# # #             / (dense_max - dense_min + 1e-9)
# # #         )

# # #         # Sparse retrieval.
# # #         tokens = tokenize(query)

# # #         sparse_norm = np.zeros(
# # #             len(self.chunks),
# # #             dtype=np.float32
# # #         )

# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)

# # #             sparse_min = np.min(scores)
# # #             sparse_max = np.max(scores)

# # #             normalized_scores = (
# # #                 (scores - sparse_min)
# # #                 / (sparse_max - sparse_min + 1e-9)
# # #             )

# # #             for c_idx, pos in enumerate(self.valid_indices):
# # #                 sparse_norm[pos] = normalized_scores[c_idx]

# # #         # Linear combination of dense and sparse scores.
# # #         fused_scores = (
# # #             alpha * dense_norm
# # #             + (1.0 - alpha) * sparse_norm
# # #         )

# # #         ranked_indices = np.argsort(fused_scores)[::-1]

# # #         results = []
# # #         doc_counts = {}

# # #         for idx in ranked_indices:
# # #             idx = int(idx)
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(self.chunks[idx])

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results


# # # # --------------------------------------------------
# # # # Reader / Generator Component
# # # # --------------------------------------------------

# # # class DocumentReader:
# # #     def __init__(self, model_name, device):
# # #         self.device = device

# # #         print(
# # #             f"Loading Reader LLM ({model_name}) on {device}..."
# # #         )

# # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# # #         if device in ("cuda", "mps"):
# # #             dtype = torch.float16
# # #         else:
# # #             dtype = torch.float32

# # #         self.model = AutoModelForCausalLM.from_pretrained(
# # #             model_name,
# # #             torch_dtype=dtype
# # #         ).to(device)

# # #         self.model.eval()

# # #         print("Reader LLM successfully loaded.")

# # #     def answer_question(self, question, context_chunks=None):
# # #         if context_chunks:
# # #             context_text = "\n\n".join(
# # #                 f"[Document: {chunk.get('title', 'Doc')}]\n"
# # #                 f"{chunk['text']}"
# # #                 for chunk in context_chunks
# # #             )

# # #             # Ablation 2: stricter answer-formatting prompt.
# # #             system_prompt = (
# # #                 "You are a precise, evidence-grounded question-answering system. "
# # #                 "Answer the question using only facts supported by the supplied "
# # #                 "context passages. Do not use outside knowledge or guess. "
# # #                 "First identify the exact entity, attribute, and relationship "
# # #                 "requested by the question. Do not confuse similar people, "
# # #                 "teams, events, dates, jersey numbers, identifiers, or amounts. "
# # #                 "Copy names, numbers, dates, and identifiers exactly as written "
# # #                 "in the context. "
# # #                 "For questions asking for a name, number, date, location, or "
# # #                 "other short fact, return only the shortest answer that fully "
# # #                 "answers the question. Do not add an explanation, introductory "
# # #                 "phrase, or unrelated detail. "
# # #                 "For why or how questions, answer in one concise sentence. "
# # #                 "If the context does not contain enough evidence to answer, "
# # #                 "return exactly: INSUFFICIENT EVIDENCE. "
# # #                 "Do not infer missing facts from a nearby passage or a different "
# # #                 "entity. Do not repeat the question."
# # #             )

# # #             user_prompt = (
# # #                 "Use the following passages as the only source of evidence. "
# # #                 "The passages may contain irrelevant information, so select "
# # #                 "only evidence relevant to the exact question.\n\n"
# # #                 f"Context passages:\n{context_text}\n\n"
# # #                 f"Question: {question}\n\n"
# # #                 "Answer with only the requested fact or INSUFFICIENT EVIDENCE:"
# # #             )

# # #         else:
# # #             system_prompt = (
# # #                 "You are a factual question-answering system. "
# # #                 "Answer concisely using internal knowledge."
# # #             )

# # #             user_prompt = (
# # #                 f"Question: {question}\n"
# # #                 "Concise answer:"
# # #             )

# # #         messages = [
# # #             {"role": "system", "content": system_prompt},
# # #             {"role": "user", "content": user_prompt}
# # #         ]

# # #         prompt_str = self.tokenizer.apply_chat_template(
# # #             messages,
# # #             tokenize=False,
# # #             add_generation_prompt=True
# # #         )

# # #         inputs = self.tokenizer(
# # #             prompt_str,
# # #             return_tensors="pt"
# # #         ).to(self.device)

# # #         with torch.no_grad():
# # #             outputs = self.model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=96,
# # #                 do_sample=False,
# # #                 pad_token_id=self.tokenizer.eos_token_id,
# # #                 eos_token_id=self.tokenizer.eos_token_id
# # #             )

# # #         raw_answer = self.tokenizer.decode(
# # #             outputs[0][inputs.input_ids.shape[1]:],
# # #             skip_special_tokens=True
# # #         )

# # #         return clean_generated_answer(raw_answer)


# # # # --------------------------------------------------
# # # # Main Generation Pipeline
# # # # --------------------------------------------------

# # # def main():
# # #     parser = argparse.ArgumentParser(
# # #         description="RAG Answer Generation - Ablation 2: Updated Prompt"
# # #     )

# # #     parser.add_argument(
# # #         "--model",
# # #         type=str,
# # #         default=READER_MODEL_NAME,
# # #         help="Hugging Face reader model ID"
# # #     )

# # #     parser.add_argument(
# # #         "--mode",
# # #         choices=[
# # #             "hybrid",
# # #             "hybrid_linear",
# # #             "dense",
# # #             "sparse",
# # #             "closed_book"
# # #         ],
# # #         default="hybrid_linear",
# # #         help="Retrieval mode"
# # #     )

# # #     parser.add_argument(
# # #         "--input",
# # #         type=str,
# # #         default=str(DEFAULT_INPUT_FILE),
# # #         help="Path to the evaluation questions JSON file"
# # #     )

# # #     parser.add_argument(
# # #         "--output",
# # #         type=str,
# # #         default=None,
# # #         help="Optional output JSON path"
# # #     )

# # #     parser.add_argument(
# # #         "--top_k",
# # #         type=int,
# # #         default=5,
# # #         help="Number of retrieved chunks to provide as context"
# # #     )

# # #     parser.add_argument(
# # #         "--andrewid",
# # #         type=str,
# # #         default=None,
# # #         help="Optional Andrew ID for leaderboard submission"
# # #     )

# # #     parser.add_argument(
# # #         "--max_questions",
# # #         type=int,
# # #         default=None,
# # #         help="Optional question limit for quick testing"
# # #     )

# # #     args = parser.parse_args()

# # #     # Automatically select the available accelerator.
# # #     if torch.cuda.is_available():
# # #         device = "cuda"
# # #     elif torch.backends.mps.is_available():
# # #         device = "mps"
# # #     else:
# # #         device = "cpu"

# # #     print(
# # #         f"Executing Ablation 2 in [{args.mode}] mode on {device}"
# # #     )

# # #     if device == "cuda":
# # #         print(f"GPU: {torch.cuda.get_device_name(0)}")

# # #     # Unique output path for this experiment.
# # #     output_path = (
# # #         Path(args.output)
# # #         if args.output
# # #         else DEFAULT_OUTPUT_DIR / "leaderboard2.json"
# # #     )

# # #     output_path.parent.mkdir(
# # #         parents=True,
# # #         exist_ok=True
# # #     )

# # #     with open(args.input, "r", encoding="utf-8") as f:
# # #         data = json.load(f)

# # #     if args.max_questions is not None:
# # #         data = data[:args.max_questions]

# # #     print(
# # #         f"Loaded {len(data)} questions from {args.input}"
# # #     )

# # #     retriever = None

# # #     if args.mode != "closed_book":
# # #         retriever = DocumentRetriever(device)

# # #     reader = DocumentReader(
# # #         args.model,
# # #         device
# # #     )

# # #     predictions = {}

# # #     if args.andrewid:
# # #         predictions["andrewid"] = args.andrewid

# # #     print(
# # #         f"\nGenerating answers for {len(data)} questions..."
# # #     )

# # #     for idx, item in enumerate(data, start=1):
# # #         question_id = str(item.get("id", idx))
# # #         question = item.get("question", "")

# # #         chunks = None

# # #         if args.mode == "hybrid":
# # #             chunks = retriever.retrieve_hybrid(
# # #                 question,
# # #                 top_k=args.top_k
# # #             )

# # #         elif args.mode == "hybrid_linear":
# # #             chunks = retriever.retrieve_hybrid_linear(
# # #                 question,
# # #                 top_k=args.top_k
# # #             )

# # #         elif args.mode == "dense":
# # #             chunks = retriever.retrieve_dense(
# # #                 question,
# # #                 top_k=args.top_k
# # #             )

# # #         elif args.mode == "sparse":
# # #             chunks = retriever.retrieve_sparse(
# # #                 question,
# # #                 top_k=args.top_k
# # #             )

# # #         answer = reader.answer_question(
# # #             question,
# # #             context_chunks=chunks
# # #         )

# # #         predictions[question_id] = answer

# # #         if idx % 25 == 0 or idx == len(data):
# # #             print(
# # #                 f"[{idx}/{len(data)}] "
# # #                 f"Q: {question[:50]}... -> A: {answer}"
# # #             )

# # #     with open(output_path, "w", encoding="utf-8") as f:
# # #         json.dump(
# # #             predictions,
# # #             f,
# # #             indent=2,
# # #             ensure_ascii=False
# # #         )

# # #     print(
# # #         f"\nGeneration complete! Saved {len(data)} answers to: "
# # #         f"{output_path}"
# # #     )


# # # if __name__ == "__main__":
# # #     main()

# # #ablation 3
# # import argparse
# # import json
# # import re
# # from pathlib import Path

# # import numpy as np
# # import torch
# # from rank_bm25 import BM25Okapi
# # from sentence_transformers import SentenceTransformer
# # from transformers import AutoModelForCausalLM, AutoTokenizer


# # # --------------------------------------------------
# # # Configuration & Paths
# # # --------------------------------------------------

# # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"
# # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "data.json"
# # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# # RRF_K = 60
# # MAX_CHUNKS_PER_DOC = 2

# # # Ablation 3: Exact-match retrieval boost.
# # EXACT_MATCH_BOOST = 0.10
# # MAX_EXACT_MATCH_BOOST = 0.30


# # # --------------------------------------------------
# # # BM25 Tokenization
# # # --------------------------------------------------

# # def tokenize(text):
# #     return re.findall(
# #         r"\b[\w]+(?:['’-][\w]+)*\b",
# #         text.lower()
# #     )


# # # --------------------------------------------------
# # # Exact-Match Feature Extraction
# # # --------------------------------------------------

# # def extract_exact_match_terms(question):
# #     """
# #     Extract useful exact-match terms from a question.

# #     Priority is given to:
# #     - Numbers and identifiers
# #     - Dates and years
# #     - Capitalized names and named entities
# #     - Multiword capitalized phrases

# #     Common question words are excluded.
# #     """

# #     terms = set()

# #     # Numbers, years, decimal-like identifiers, and alphanumeric IDs.
# #     numeric_patterns = re.findall(
# #         r"\b(?:[A-Za-z]*\d[\w.-]*|\d[\w.-]*)\b",
# #         question
# #     )

# #     for term in numeric_patterns:
# #         normalized = term.strip(".,;:!?()[]{}\"'")
# #         if len(normalized) >= 2:
# #             terms.add(normalized.lower())

# #     # Capitalized words and adjacent capitalized phrases.
# #     capitalized_patterns = re.findall(
# #         r"\b[A-Z][a-zA-Z0-9'’-]*(?:\s+[A-Z][a-zA-Z0-9'’-]*)*\b",
# #         question
# #     )

# #     stop_terms = {
# #         "Who", "What", "When", "Where", "Why", "How",
# #         "Which", "Whose", "Is", "Are", "Was", "Were",
# #         "Did", "Does", "Do", "Has", "Have", "Had",
# #         "The", "A", "An", "In", "On", "At", "For",
# #         "From", "To", "Of", "And", "Or", "With",
# #         "According", "Please", "Tell", "Me"
# #     }

# #     for phrase in capitalized_patterns:
# #         words = phrase.split()

# #         # Add meaningful capitalized words and multiword names.
# #         filtered_words = [
# #             word for word in words
# #             if word not in stop_terms
# #         ]

# #         if filtered_words:
# #             cleaned_phrase = " ".join(filtered_words).strip()

# #             if len(cleaned_phrase) >= 2:
# #                 terms.add(cleaned_phrase.lower())

# #             for word in filtered_words:
# #                 if len(word) >= 3:
# #                     terms.add(word.lower())

# #     # Remove overly common question terms.
# #     stop_words = {
# #         "who", "what", "when", "where", "why", "how",
# #         "which", "whose", "the", "and", "for", "from",
# #         "with", "about", "does", "did", "was", "were",
# #         "are", "is", "has", "have", "had", "can",
# #         "could", "would", "should", "tell", "please"
# #     }

# #     terms = {
# #         term for term in terms
# #         if term not in stop_words
# #     }

# #     return sorted(terms)


# # def calculate_exact_match_boost(question, chunk_text):
# #     """
# #     Calculate an additive boost for exact terms found in a chunk.

# #     Each extracted term contributes EXACT_MATCH_BOOST.
# #     The total is capped at MAX_EXACT_MATCH_BOOST.

# #     Matching is case-insensitive and uses word boundaries for
# #     individual terms. Multiword phrases are matched as phrases.
# #     """

# #     terms = extract_exact_match_terms(question)

# #     if not terms:
# #         return 0.0

# #     chunk_lower = chunk_text.lower()
# #     matches = 0

# #     for term in terms:
# #         escaped_term = re.escape(term)

# #         # Require word boundaries to avoid accidental substring matches.
# #         pattern = rf"(?<!\w){escaped_term}(?!\w)"

# #         if re.search(pattern, chunk_lower):
# #             matches += 1

# #     boost = matches * EXACT_MATCH_BOOST

# #     return min(boost, MAX_EXACT_MATCH_BOOST)


# # # --------------------------------------------------
# # # Answer Cleaning
# # # --------------------------------------------------

# # def clean_generated_answer(text):
# #     """Remove common conversational filler and normalize short answers."""

# #     if not text:
# #         return ""

# #     text = text.strip()

# #     # Remove markdown formatting and surrounding quotation marks.
# #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# #     text = re.sub(r'^"|"$', "", text).strip()

# #     # Remove common conversational preambles.
# #     patterns = [
# #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# #         r"^the answer is[:\s]*",
# #         r"^the correct answer is[:\s]*",
# #         r"^sure[,!]?\s*",
# #         r"^in the (?:provided )?context[,:]?\s*",
# #         r"^from the (?:provided )?text[,:]?\s*",
# #     ]

# #     for pattern in patterns:
# #         text = re.sub(
# #             pattern,
# #             "",
# #             text,
# #             flags=re.IGNORECASE
# #         ).strip()

# #     # Rejoin numbers split by spaces.
# #     for _ in range(3):
# #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# #     # Remove trailing periods from short entity/fact answers.
# #     if len(text.split()) <= 5 and text.endswith("."):
# #         text = text[:-1].strip()

# #     return text


# # # --------------------------------------------------
# # # Retrieval Components
# # # --------------------------------------------------

# # class DocumentRetriever:
# #     def __init__(self, device):
# #         print("Loading chunks and embedding index...")

# #         self.chunks = []

# #         with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
# #             for line in f:
# #                 if line.strip():
# #                     self.chunks.append(json.loads(line))

# #         self.embeddings = np.load(VECTORS_FILE)

# #         self.metadata = []

# #         with open(METADATA_FILE, "r", encoding="utf-8") as f:
# #             for line in f:
# #                 if line.strip():
# #                     self.metadata.append(json.loads(line))

# #         if not (
# #             len(self.chunks) == len(self.embeddings) == len(self.metadata)
# #         ):
# #             raise ValueError(
# #                 "Index mismatch: chunks, embeddings, and metadata must have "
# #                 "the same number of entries. Regenerate the index."
# #             )

# #         print("Loading sentence-transformers embedding model...")

# #         self.embed_model = SentenceTransformer(
# #             EMBEDDING_MODEL_NAME,
# #             device=device
# #         )

# #         print("Building BM25 index...")

# #         corpus = [
# #             tokenize(chunk["text"])
# #             for chunk in self.chunks
# #         ]

# #         self.valid_indices = [
# #             i for i, tokens in enumerate(corpus) if tokens
# #         ]

# #         valid_corpus = [
# #             corpus[i] for i in self.valid_indices
# #         ]

# #         self.bm25 = BM25Okapi(valid_corpus)

# #         print(
# #             f"Retriever initialized with {len(self.chunks)} chunks."
# #         )

# #     def retrieve_dense(self, query, top_k=5):
# #         query_vec = self.embed_model.encode(
# #             query,
# #             normalize_embeddings=True,
# #             convert_to_numpy=True
# #         )

# #         similarities = self.embeddings @ query_vec
# #         ranked_indices = np.argsort(similarities)[::-1]

# #         results = []
# #         doc_counts = {}

# #         for idx in ranked_indices:
# #             idx = int(idx)
# #             doc_id = self.metadata[idx].get("document_id", str(idx))

# #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# #                 continue

# #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# #             results.append(self.chunks[idx])

# #             if len(results) >= top_k:
# #                 break

# #         return results

# #     def retrieve_sparse(self, query, top_k=5):
# #         tokens = tokenize(query)

# #         if not tokens:
# #             return []

# #         scores = self.bm25.get_scores(tokens)
# #         ranked_positions = np.argsort(scores)[::-1]

# #         results = []
# #         doc_counts = {}

# #         for pos in ranked_positions:
# #             idx = self.valid_indices[int(pos)]
# #             doc_id = self.metadata[idx].get("document_id", str(idx))

# #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# #                 continue

# #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# #             results.append(self.chunks[idx])

# #             if len(results) >= top_k:
# #                 break

# #         return results

# #     def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
# #         # Dense retrieval.
# #         query_vec = self.embed_model.encode(
# #             query,
# #             normalize_embeddings=True,
# #             convert_to_numpy=True
# #         )

# #         similarities = self.embeddings @ query_vec
# #         dense_ranked = np.argsort(similarities)[::-1][:candidate_k]

# #         # Sparse retrieval.
# #         tokens = tokenize(query)
# #         sparse_ranked = []

# #         if tokens:
# #             scores = self.bm25.get_scores(tokens)
# #             sparse_positions = np.argsort(scores)[::-1][:candidate_k]

# #             sparse_ranked = [
# #                 self.valid_indices[int(pos)]
# #                 for pos in sparse_positions
# #             ]

# #         # Reciprocal Rank Fusion.
# #         rrf_scores = {}

# #         for rank, idx in enumerate(dense_ranked, start=1):
# #             idx = int(idx)
# #             rrf_scores[idx] = (
# #                 rrf_scores.get(idx, 0.0)
# #                 + 1.0 / (RRF_K + rank)
# #             )

# #         for rank, idx in enumerate(sparse_ranked, start=1):
# #             rrf_scores[idx] = (
# #                 rrf_scores.get(idx, 0.0)
# #                 + 1.0 / (RRF_K + rank)
# #             )

# #         ranked_indices = sorted(
# #             rrf_scores.keys(),
# #             key=lambda i: rrf_scores[i],
# #             reverse=True
# #         )

# #         results = []
# #         doc_counts = {}

# #         for idx in ranked_indices:
# #             doc_id = self.metadata[idx].get("document_id", str(idx))

# #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# #                 continue

# #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# #             results.append(self.chunks[idx])

# #             if len(results) >= top_k:
# #                 break

# #         return results

# #     def retrieve_hybrid_linear(
# #         self,
# #         query,
# #         top_k=5,
# #         alpha=0.5,
# #         exact_match_boost=True
# #     ):
# #         # Dense retrieval.
# #         query_vec = self.embed_model.encode(
# #             query,
# #             normalize_embeddings=True,
# #             convert_to_numpy=True
# #         )

# #         similarities = self.embeddings @ query_vec

# #         dense_min = np.min(similarities)
# #         dense_max = np.max(similarities)

# #         dense_norm = (
# #             (similarities - dense_min)
# #             / (dense_max - dense_min + 1e-9)
# #         )

# #         # Sparse retrieval.
# #         tokens = tokenize(query)

# #         sparse_norm = np.zeros(
# #             len(self.chunks),
# #             dtype=np.float32
# #         )

# #         if tokens:
# #             scores = self.bm25.get_scores(tokens)

# #             sparse_min = np.min(scores)
# #             sparse_max = np.max(scores)

# #             normalized_scores = (
# #                 (scores - sparse_min)
# #                 / (sparse_max - sparse_min + 1e-9)
# #             )

# #             for c_idx, pos in enumerate(self.valid_indices):
# #                 sparse_norm[pos] = normalized_scores[c_idx]

# #         # Original hybrid-linear fusion score.
# #         fused_scores = (
# #             alpha * dense_norm
# #             + (1.0 - alpha) * sparse_norm
# #         )

# #         # Ablation 3: Add exact-match boosts to fused scores.
# #         if exact_match_boost:
# #             for idx, chunk in enumerate(self.chunks):
# #                 chunk_text = chunk.get("text", "")

# #                 boost = calculate_exact_match_boost(
# #                     query,
# #                     chunk_text
# #                 )

# #                 fused_scores[idx] += boost

# #         ranked_indices = np.argsort(fused_scores)[::-1]

# #         results = []
# #         doc_counts = {}

# #         for idx in ranked_indices:
# #             idx = int(idx)
# #             doc_id = self.metadata[idx].get("document_id", str(idx))

# #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# #                 continue

# #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# #             results.append(self.chunks[idx])

# #             if len(results) >= top_k:
# #                 break

# #         return results


# # # --------------------------------------------------
# # # Reader / Generator Component
# # # --------------------------------------------------

# # class DocumentReader:
# #     def __init__(self, model_name, device):
# #         self.device = device

# #         print(
# #             f"Loading Reader LLM ({model_name}) on {device}..."
# #         )

# #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# #         if device in ("cuda", "mps"):
# #             dtype = torch.float16
# #         else:
# #             dtype = torch.float32

# #         self.model = AutoModelForCausalLM.from_pretrained(
# #             model_name,
# #             torch_dtype=dtype
# #         ).to(device)

# #         self.model.eval()

# #         print("Reader LLM successfully loaded.")

# #     def answer_question(self, question, context_chunks=None):
# #         if context_chunks:
# #             context_text = "\n\n".join(
# #                 f"[Document: {chunk.get('title', 'Doc')}]\n"
# #                 f"{chunk['text']}"
# #                 for chunk in context_chunks
# #             )

# #             # Keep the updated prompt from Ablation 2.
# #             system_prompt = (
# #                 "You are a precise, evidence-grounded question-answering system. "
# #                 "Answer the question using only facts supported by the supplied "
# #                 "context passages. Do not use outside knowledge or guess. "
# #                 "First identify the exact entity, attribute, and relationship "
# #                 "requested by the question. Do not confuse similar people, "
# #                 "teams, events, dates, jersey numbers, identifiers, or amounts. "
# #                 "Copy names, numbers, dates, and identifiers exactly as written "
# #                 "in the context. "
# #                 "For questions asking for a name, number, date, location, or "
# #                 "other short fact, return only the shortest answer that fully "
# #                 "answers the question. Do not add an explanation, introductory "
# #                 "phrase, or unrelated detail. "
# #                 "For why or how questions, answer in one concise sentence. "
# #                 "If the context does not contain enough evidence to answer, "
# #                 "return exactly: INSUFFICIENT EVIDENCE. "
# #                 "Do not infer missing facts from a nearby passage or a different "
# #                 "entity. Do not repeat the question."
# #             )

# #             user_prompt = (
# #                 "Use the following passages as the only source of evidence. "
# #                 "The passages may contain irrelevant information, so select "
# #                 "only evidence relevant to the exact question.\n\n"
# #                 f"Context passages:\n{context_text}\n\n"
# #                 f"Question: {question}\n\n"
# #                 "Answer with only the requested fact or INSUFFICIENT EVIDENCE:"
# #             )

# #         else:
# #             system_prompt = (
# #                 "You are a factual question-answering system. "
# #                 "Answer concisely using internal knowledge."
# #             )

# #             user_prompt = (
# #                 f"Question: {question}\n"
# #                 "Concise answer:"
# #             )

# #         messages = [
# #             {"role": "system", "content": system_prompt},
# #             {"role": "user", "content": user_prompt}
# #         ]

# #         prompt_str = self.tokenizer.apply_chat_template(
# #             messages,
# #             tokenize=False,
# #             add_generation_prompt=True
# #         )

# #         inputs = self.tokenizer(
# #             prompt_str,
# #             return_tensors="pt"
# #         ).to(self.device)

# #         with torch.no_grad():
# #             outputs = self.model.generate(
# #                 **inputs,
# #                 max_new_tokens=96,
# #                 do_sample=False,
# #                 pad_token_id=self.tokenizer.eos_token_id,
# #                 eos_token_id=self.tokenizer.eos_token_id
# #             )

# #         raw_answer = self.tokenizer.decode(
# #             outputs[0][inputs.input_ids.shape[1]:],
# #             skip_special_tokens=True
# #         )

# #         return clean_generated_answer(raw_answer)


# # # --------------------------------------------------
# # # Main Generation Pipeline
# # # --------------------------------------------------

# # def main():
# #     parser = argparse.ArgumentParser(
# #         description="RAG Answer Generation - Ablation 3: Exact-Match Boost"
# #     )

# #     parser.add_argument(
# #         "--model",
# #         type=str,
# #         default=READER_MODEL_NAME,
# #         help="Hugging Face reader model ID"
# #     )

# #     parser.add_argument(
# #         "--mode",
# #         choices=[
# #             "hybrid",
# #             "hybrid_linear",
# #             "dense",
# #             "sparse",
# #             "closed_book"
# #         ],
# #         default="hybrid_linear",
# #         help="Retrieval mode"
# #     )

# #     parser.add_argument(
# #         "--input",
# #         type=str,
# #         default=str(DEFAULT_INPUT_FILE),
# #         help="Path to the evaluation questions JSON file"
# #     )

# #     parser.add_argument(
# #         "--output",
# #         type=str,
# #         default=None,
# #         help="Optional output JSON path"
# #     )

# #     parser.add_argument(
# #         "--top_k",
# #         type=int,
# #         default=5,
# #         help="Number of retrieved chunks to provide as context"
# #     )

# #     parser.add_argument(
# #         "--andrewid",
# #         type=str,
# #         default=None,
# #         help="Optional Andrew ID for leaderboard submission"
# #     )

# #     parser.add_argument(
# #         "--max_questions",
# #         type=int,
# #         default=None,
# #         help="Optional question limit for quick testing"
# #     )

# #     args = parser.parse_args()

# #     # Automatically select the available accelerator.
# #     if torch.cuda.is_available():
# #         device = "cuda"
# #     elif torch.backends.mps.is_available():
# #         device = "mps"
# #     else:
# #         device = "cpu"

# #     print(
# #         f"Executing Ablation 3 in [{args.mode}] mode on {device}"
# #     )

# #     if device == "cuda":
# #         print(f"GPU: {torch.cuda.get_device_name(0)}")

# #     output_path = (
# #         Path(args.output)
# #         if args.output
# #         else DEFAULT_OUTPUT_DIR / "leaderboard3.json"
# #     )

# #     output_path.parent.mkdir(
# #         parents=True,
# #         exist_ok=True
# #     )

# #     with open(args.input, "r", encoding="utf-8") as f:
# #         data = json.load(f)

# #     if args.max_questions is not None:
# #         data = data[:args.max_questions]

# #     print(
# #         f"Loaded {len(data)} questions from {args.input}"
# #     )

# #     retriever = None

# #     if args.mode != "closed_book":
# #         retriever = DocumentRetriever(device)

# #     reader = DocumentReader(
# #         args.model,
# #         device
# #     )

# #     predictions = {}

# #     if args.andrewid:
# #         predictions["andrewid"] = args.andrewid

# #     print(
# #         f"\nGenerating answers for {len(data)} questions..."
# #     )

# #     for idx, item in enumerate(data, start=1):
# #         question_id = str(item.get("id", idx))
# #         question = item.get("question", "")

# #         chunks = None

# #         if args.mode == "hybrid":
# #             chunks = retriever.retrieve_hybrid(
# #                 question,
# #                 top_k=args.top_k
# #             )

# #         elif args.mode == "hybrid_linear":
# #             chunks = retriever.retrieve_hybrid_linear(
# #                 question,
# #                 top_k=args.top_k,
# #                 exact_match_boost=True
# #             )

# #         elif args.mode == "dense":
# #             chunks = retriever.retrieve_dense(
# #                 question,
# #                 top_k=args.top_k
# #             )

# #         elif args.mode == "sparse":
# #             chunks = retriever.retrieve_sparse(
# #                 question,
# #                 top_k=args.top_k
# #             )

# #         answer = reader.answer_question(
# #             question,
# #             context_chunks=chunks
# #         )

# #         predictions[question_id] = answer

# #         if idx % 25 == 0 or idx == len(data):
# #             print(
# #                 f"[{idx}/{len(data)}] "
# #                 f"Q: {question[:50]}... -> A: {answer}"
# #             )

# #     with open(output_path, "w", encoding="utf-8") as f:
# #         json.dump(
# #             predictions,
# #             f,
# #             indent=2,
# #             ensure_ascii=False
# #         )

# #     print(
# #         f"\nGeneration complete! Saved {len(data)} answers to: "
# #         f"{output_path}"
# #     )


# # if __name__ == "__main__":
# #     main()

# # #ablation 4
# import argparse
# import json
# import re
# from pathlib import Path

# import numpy as np
# import torch
# from rank_bm25 import BM25Okapi
# from sentence_transformers import SentenceTransformer, CrossEncoder
# from transformers import AutoModelForCausalLM, AutoTokenizer


# # --------------------------------------------------
# # Configuration & Paths
# # --------------------------------------------------

# PROJECT_DIR = Path(__file__).resolve().parent.parent

# CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"
# DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "data.json"
# DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# MAX_CHUNKS_PER_DOC = 2
# RERANK_CANDIDATE_K = 20


# # --------------------------------------------------
# # BM25 Tokenization
# # --------------------------------------------------

# def tokenize(text):
#     return re.findall(
#         r"\b[\w]+(?:['’-][\w]+)*\b",
#         text.lower()
#     )


# # --------------------------------------------------
# # Answer Cleaning
# # --------------------------------------------------

# def clean_generated_answer(text):
#     """Remove common conversational filler and normalize short answers."""

#     if not text:
#         return ""

#     text = text.strip()

#     # Remove markdown formatting and surrounding quotation marks.
#     text = re.sub(r"^\*+|\*+$", "", text).strip()
#     text = re.sub(r'^"|"$', "", text).strip()

#     # Remove common conversational preambles.
#     patterns = [
#         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
#         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
#         r"^the answer is[:\s]*",
#         r"^the correct answer is[:\s]*",
#         r"^sure[,!]?\s*",
#         r"^in the (?:provided )?context[,:]?\s*",
#         r"^from the (?:provided )?text[,:]?\s*",
#     ]

#     for pattern in patterns:
#         text = re.sub(
#             pattern,
#             "",
#             text,
#             flags=re.IGNORECASE
#         ).strip()

#     # Rejoin numbers split by spaces.
#     for _ in range(3):
#         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

#     # Remove trailing periods from short entity/fact answers.
#     if len(text.split()) <= 5 and text.endswith("."):
#         text = text[:-1].strip()

#     return text


# # --------------------------------------------------
# # Retrieval Components
# # --------------------------------------------------

# class DocumentRetriever:
#     def __init__(self, device):
#         print("Loading chunks and embedding index...")

#         self.chunks = []

#         with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
#             for line in f:
#                 if line.strip():
#                     self.chunks.append(json.loads(line))

#         self.embeddings = np.load(VECTORS_FILE)

#         self.metadata = []

#         with open(METADATA_FILE, "r", encoding="utf-8") as f:
#             for line in f:
#                 if line.strip():
#                     self.metadata.append(json.loads(line))

#         if not (
#             len(self.chunks) == len(self.embeddings) == len(self.metadata)
#         ):
#             raise ValueError(
#                 "Index mismatch: chunks, embeddings, and metadata must have "
#                 "the same number of entries. Regenerate the index."
#             )

#         print("Loading sentence-transformers embedding model...")

#         self.embed_model = SentenceTransformer(
#             EMBEDDING_MODEL_NAME,
#             device=device
#         )

#         print("Building BM25 index...")

#         corpus = [
#             tokenize(chunk["text"])
#             for chunk in self.chunks
#         ]

#         self.valid_indices = [
#             i for i, tokens in enumerate(corpus) if tokens
#         ]

#         valid_corpus = [
#             corpus[i] for i in self.valid_indices
#         ]

#         self.bm25 = BM25Okapi(valid_corpus)

#         print(
#             f"Retriever initialized with {len(self.chunks)} chunks."
#         )

#     def retrieve_hybrid_linear_candidates(
#         self,
#         query,
#         candidate_k=RERANK_CANDIDATE_K,
#         alpha=0.5
#     ):
#         """
#         Return the top hybrid-linear candidates before reranking.

#         Exact-match boosting is deliberately disabled for Ablation 4.
#         """

#         # Dense retrieval scores.
#         query_vec = self.embed_model.encode(
#             query,
#             normalize_embeddings=True,
#             convert_to_numpy=True
#         )

#         similarities = self.embeddings @ query_vec

#         dense_min = np.min(similarities)
#         dense_max = np.max(similarities)

#         dense_norm = (
#             (similarities - dense_min)
#             / (dense_max - dense_min + 1e-9)
#         )

#         # BM25 scores.
#         tokens = tokenize(query)

#         sparse_norm = np.zeros(
#             len(self.chunks),
#             dtype=np.float32
#         )

#         if tokens:
#             scores = self.bm25.get_scores(tokens)

#             sparse_min = np.min(scores)
#             sparse_max = np.max(scores)

#             normalized_scores = (
#                 (scores - sparse_min)
#                 / (sparse_max - sparse_min + 1e-9)
#             )

#             for c_idx, pos in enumerate(self.valid_indices):
#                 sparse_norm[pos] = normalized_scores[c_idx]

#         # Hybrid-linear fusion.
#         fused_scores = (
#             alpha * dense_norm
#             + (1.0 - alpha) * sparse_norm
#         )

#         ranked_indices = np.argsort(fused_scores)[::-1]

#         candidates = []
#         doc_counts = {}

#         # Keep enough candidates for reranking while limiting duplicates
#         # from the same source document.
#         for idx in ranked_indices:
#             idx = int(idx)
#             doc_id = self.metadata[idx].get("document_id", str(idx))

#             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
#                 continue

#             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
#             candidates.append(self.chunks[idx])

#             if len(candidates) >= candidate_k:
#                 break

#         return candidates


# # --------------------------------------------------
# # Cross-Encoder Reranker
# # --------------------------------------------------

# class DocumentReranker:
#     def __init__(self, device):
#         print(
#             f"Loading cross-encoder reranker "
#             f"({RERANKER_MODEL_NAME}) on {device}..."
#         )

#         self.model = CrossEncoder(
#             RERANKER_MODEL_NAME,
#             device=device
#         )

#         print("Cross-encoder reranker loaded.")

#     def rerank(self, question, candidate_chunks, top_k=5):
#         """
#         Score each question-passage pair and return the top-ranked chunks.

#         The cross-encoder scores relevance directly using the question and
#         passage together. It does not use answer labels or reference answers.
#         """

#         if not candidate_chunks:
#             return []

#         pairs = [
#             (question, chunk.get("text", ""))
#             for chunk in candidate_chunks
#         ]

#         scores = self.model.predict(
#             pairs,
#             show_progress_bar=False
#         )

#         ranked = sorted(
#             zip(scores, candidate_chunks),
#             key=lambda item: float(item[0]),
#             reverse=True
#         )

#         # Apply the same maximum-per-document rule after reranking.
#         results = []
#         doc_counts = {}

#         for score, chunk in ranked:
#             # Prefer document ID stored in the chunk; fall back to URL.
#             doc_id = (
#                 chunk.get("document_id")
#                 or chunk.get("url")
#                 or chunk.get("source")
#                 or chunk.get("id")
#                 or chunk.get("title")
#                 or str(id(chunk))
#             )

#             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
#                 continue

#             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
#             results.append(chunk)

#             if len(results) >= top_k:
#                 break

#         return results


# # --------------------------------------------------
# # Reader / Generator Component
# # --------------------------------------------------

# class DocumentReader:
#     def __init__(self, model_name, device):
#         self.device = device

#         print(
#             f"Loading Reader LLM ({model_name}) on {device}..."
#         )

#         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

#         if device in ("cuda", "mps"):
#             dtype = torch.float16
#         else:
#             dtype = torch.float32

#         self.model = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             torch_dtype=dtype
#         ).to(device)

#         self.model.eval()

#         print("Reader LLM successfully loaded.")

#     def answer_question(self, question, context_chunks=None):
#         if context_chunks:
#             context_text = "\n\n".join(
#                 f"[Document: {chunk.get('title', 'Doc')}]\n"
#                 f"{chunk['text']}"
#                 for chunk in context_chunks
#             )

#             # Keep the updated prompt from Ablation 2.
#             system_prompt = (
#                 "You are a precise, evidence-grounded question-answering system. "
#                 "Answer the question using only facts supported by the supplied "
#                 "context passages. Do not use outside knowledge or guess. "
#                 "First identify the exact entity, attribute, and relationship "
#                 "requested by the question. Do not confuse similar people, "
#                 "teams, events, dates, jersey numbers, identifiers, or amounts. "
#                 "Copy names, numbers, dates, and identifiers exactly as written "
#                 "in the context. "
#                 "For questions asking for a name, number, date, location, or "
#                 "other short fact, return only the shortest answer that fully "
#                 "answers the question. Do not add an explanation, introductory "
#                 "phrase, or unrelated detail. "
#                 "For why or how questions, answer in one concise sentence. "
#                 "If the context does not contain enough evidence to answer, "
#                 "return exactly: INSUFFICIENT EVIDENCE. "
#                 "Do not infer missing facts from a nearby passage or a different "
#                 "entity. Do not repeat the question."
#             )

#             user_prompt = (
#                 "Use the following passages as the only source of evidence. "
#                 "The passages may contain irrelevant information, so select "
#                 "only evidence relevant to the exact question.\n\n"
#                 f"Context passages:\n{context_text}\n\n"
#                 f"Question: {question}\n\n"
#                 "Answer with only the requested fact or INSUFFICIENT EVIDENCE:"
#             )

#         else:
#             system_prompt = (
#                 "You are a factual question-answering system. "
#                 "Answer concisely using internal knowledge."
#             )

#             user_prompt = (
#                 f"Question: {question}\n"
#                 "Concise answer:"
#             )

#         messages = [
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": user_prompt}
#         ]

#         prompt_str = self.tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True
#         )

#         inputs = self.tokenizer(
#             prompt_str,
#             return_tensors="pt"
#         ).to(self.device)

#         with torch.no_grad():
#             outputs = self.model.generate(
#                 **inputs,
#                 max_new_tokens=96,
#                 do_sample=False,
#                 pad_token_id=self.tokenizer.eos_token_id,
#                 eos_token_id=self.tokenizer.eos_token_id
#             )

#         raw_answer = self.tokenizer.decode(
#             outputs[0][inputs.input_ids.shape[1]:],
#             skip_special_tokens=True
#         )

#         return clean_generated_answer(raw_answer)


# # --------------------------------------------------
# # Main Generation Pipeline
# # --------------------------------------------------

# def main():
#     parser = argparse.ArgumentParser(
#         description="RAG Answer Generation - Ablation 4: Cross-Encoder Reranking"
#     )

#     parser.add_argument(
#         "--model",
#         type=str,
#         default=READER_MODEL_NAME,
#         help="Hugging Face reader model ID"
#     )

#     parser.add_argument(
#         "--input",
#         type=str,
#         default=str(DEFAULT_INPUT_FILE),
#         help="Path to the evaluation questions JSON file"
#     )

#     parser.add_argument(
#         "--output",
#         type=str,
#         default=None,
#         help="Optional output JSON path"
#     )

#     parser.add_argument(
#         "--top_k",
#         type=int,
#         default=5,
#         help="Number of reranked chunks supplied to the reader"
#     )

#     parser.add_argument(
#         "--candidate_k",
#         type=int,
#         default=RERANK_CANDIDATE_K,
#         help="Number of hybrid-linear candidates to rerank"
#     )

#     parser.add_argument(
#         "--andrewid",
#         type=str,
#         default=None,
#         help="Optional Andrew ID for leaderboard submission"
#     )

#     parser.add_argument(
#         "--max_questions",
#         type=int,
#         default=None,
#         help="Optional question limit for quick testing"
#     )

#     args = parser.parse_args()

#     # Automatically select the available accelerator.
#     if torch.cuda.is_available():
#         device = "cuda"
#     elif torch.backends.mps.is_available():
#         device = "mps"
#     else:
#         device = "cpu"

#     print(
#         f"Executing Ablation 4: Hybrid-linear + reranking on {device}"
#     )

#     if device == "cuda":
#         print(f"GPU: {torch.cuda.get_device_name(0)}")

#     output_path = (
#         Path(args.output)
#         if args.output
#         else DEFAULT_OUTPUT_DIR / "leaderboard4.json"
#     )

#     output_path.parent.mkdir(
#         parents=True,
#         exist_ok=True
#     )

#     with open(args.input, "r", encoding="utf-8") as f:
#         data = json.load(f)

#     if args.max_questions is not None:
#         data = data[:args.max_questions]

#     print(
#         f"Loaded {len(data)} questions from {args.input}"
#     )

#     retriever = DocumentRetriever(device)
#     reranker = DocumentReranker(device)
#     reader = DocumentReader(args.model, device)

#     predictions = {}

#     if args.andrewid:
#         predictions["andrewid"] = args.andrewid

#     print(
#         f"\nGenerating answers for {len(data)} questions..."
#     )

#     for idx, item in enumerate(data, start=1):
#         question_id = str(item.get("id", idx))
#         question = item.get("question", "")

#         # Stage 1: Retrieve candidates using hybrid-linear retrieval.
#         candidates = retriever.retrieve_hybrid_linear_candidates(
#             question,
#             candidate_k=args.candidate_k,
#             alpha=0.5
#         )

#         # Stage 2: Rerank candidates with the cross-encoder.
#         chunks = reranker.rerank(
#             question,
#             candidates,
#             top_k=args.top_k
#         )

#         # Stage 3: Generate an answer using the Ablation 2 prompt.
#         answer = reader.answer_question(
#             question,
#             context_chunks=chunks
#         )

#         predictions[question_id] = answer

#         if idx % 25 == 0 or idx == len(data):
#             print(
#                 f"[{idx}/{len(data)}] "
#                 f"Q: {question[:50]}... -> A: {answer}"
#             )

#     with open(output_path, "w", encoding="utf-8") as f:
#         json.dump(
#             predictions,
#             f,
#             indent=2,
#             ensure_ascii=False
#         )

#     print(
#         f"\nGeneration complete! Saved {len(data)} answers to: "
#         f"{output_path}"
#     )


# if __name__ == "__main__":
#     main()


# # #ablation 5
# # # import argparse
# # # import json
# # # import re
# # # from pathlib import Path

# # # import numpy as np
# # # import torch
# # # from rank_bm25 import BM25Okapi
# # # from sentence_transformers import SentenceTransformer, CrossEncoder
# # # from transformers import AutoModelForCausalLM, AutoTokenizer


# # # # --------------------------------------------------
# # # # Configuration & Paths
# # # # --------------------------------------------------

# # # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"

# # # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "private_data.json"
# # # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # # RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# # # READER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# # # MAX_CHUNKS_PER_DOC = 2

# # # RERANK_CANDIDATE_K = 20

# # # EXACT_MATCH_BOOST = 0.10
# # # MAX_EXACT_MATCH_BOOST = 0.30


# # # # --------------------------------------------------
# # # # Device Selection
# # # # --------------------------------------------------

# # # def get_device():
# # #     """Prefer CUDA, then Apple Silicon MPS, then CPU."""

# # #     if torch.cuda.is_available():
# # #         device = "cuda"
# # #     elif torch.backends.mps.is_available():
# # #         device = "mps"
# # #     else:
# # #         device = "cpu"

# # #     print(f"Selected device: {device}")

# # #     if device == "cuda":
# # #         print(f"GPU: {torch.cuda.get_device_name(0)}")

# # #     return device


# # # # --------------------------------------------------
# # # # BM25 Tokenization
# # # # --------------------------------------------------

# # # def tokenize(text):
# # #     return re.findall(
# # #         r"\b[\w]+(?:['’-][\w]+)*\b",
# # #         text.lower()
# # #     )


# # # # --------------------------------------------------
# # # # Exact-Match Feature Extraction
# # # # --------------------------------------------------

# # # def extract_exact_match_terms(question):
# # #     """
# # #     Extract potential exact-match terms from a question.

# # #     Priority:
# # #     - Numbers and identifiers
# # #     - Years and dates
# # #     - Capitalized names and multiword entities

# # #     Common question words are excluded.
# # #     """

# # #     terms = set()

# # #     # Extract numbers, years, and alphanumeric identifiers.
# # #     numeric_patterns = re.findall(
# # #         r"\b(?:[A-Za-z]*\d[\w.-]*|\d[\w.-]*)\b",
# # #         question
# # #     )

# # #     for term in numeric_patterns:
# # #         normalized = term.strip(".,;:!?()[]{}\"'").lower()

# # #         if len(normalized) >= 2:
# # #             terms.add(normalized)

# # #     # Extract capitalized phrases.
# # #     capitalized_patterns = re.findall(
# # #         r"\b[A-Z][a-zA-Z0-9'’-]*(?:\s+[A-Z][a-zA-Z0-9'’-]*)*\b",
# # #         question
# # #     )

# # #     stop_terms = {
# # #         "Who", "What", "When", "Where", "Why", "How",
# # #         "Which", "Whose", "Is", "Are", "Was", "Were",
# # #         "Did", "Does", "Do", "Has", "Have", "Had",
# # #         "The", "A", "An", "In", "On", "At", "For",
# # #         "From", "To", "Of", "And", "Or", "With",
# # #         "According", "Please", "Tell", "Me"
# # #     }

# # #     for phrase in capitalized_patterns:
# # #         words = phrase.split()

# # #         filtered_words = [
# # #             word for word in words
# # #             if word not in stop_terms
# # #         ]

# # #         if not filtered_words:
# # #             continue

# # #         cleaned_phrase = " ".join(filtered_words).strip()

# # #         if len(cleaned_phrase) >= 2:
# # #             terms.add(cleaned_phrase.lower())

# # #         for word in filtered_words:
# # #             if len(word) >= 3:
# # #                 terms.add(word.lower())

# # #     stop_words = {
# # #         "who", "what", "when", "where", "why", "how",
# # #         "which", "whose", "the", "and", "for", "from",
# # #         "with", "about", "does", "did", "was", "were",
# # #         "are", "is", "has", "have", "had", "can",
# # #         "could", "would", "should", "tell", "please"
# # #     }

# # #     terms = {
# # #         term for term in terms
# # #         if term not in stop_words
# # #     }

# # #     return sorted(terms)


# # # def calculate_exact_match_boost(question, chunk_text):
# # #     """
# # #     Calculate the additive exact-match boost for a passage.

# # #     Each matching term contributes 0.10, up to a maximum of 0.30.
# # #     Matching is case-insensitive and respects word boundaries.
# # #     """

# # #     terms = extract_exact_match_terms(question)

# # #     if not terms:
# # #         return 0.0

# # #     chunk_lower = chunk_text.lower()
# # #     matches = 0

# # #     for term in terms:
# # #         pattern = rf"(?<!\w){re.escape(term)}(?!\w)"

# # #         if re.search(pattern, chunk_lower):
# # #             matches += 1

# # #     return min(
# # #         matches * EXACT_MATCH_BOOST,
# # #         MAX_EXACT_MATCH_BOOST
# # #     )


# # # # --------------------------------------------------
# # # # Answer Cleaning
# # # # --------------------------------------------------

# # # def clean_generated_answer(text):
# # #     """Remove common conversational filler and normalize short answers."""

# # #     if not text:
# # #         return ""

# # #     text = text.strip()

# # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # #     text = re.sub(r'^"|"$', "", text).strip()

# # #     patterns = [
# # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # #         r"^the answer is[:\s]*",
# # #         r"^the correct answer is[:\s]*",
# # #         r"^sure[,!]?\s*",
# # #         r"^in the (?:provided )?context[,:]?\s*",
# # #         r"^from the (?:provided )?text[,:]?\s*",
# # #     ]

# # #     for pattern in patterns:
# # #         text = re.sub(
# # #             pattern,
# # #             "",
# # #             text,
# # #             flags=re.IGNORECASE
# # #         ).strip()

# # #     for _ in range(3):
# # #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# # #     if len(text.split()) <= 5 and text.endswith("."):
# # #         text = text[:-1].strip()

# # #     return text


# # # # --------------------------------------------------
# # # # Retriever
# # # # --------------------------------------------------

# # # class DocumentRetriever:
# # #     def __init__(self, device):
# # #         print("Loading chunks and embedding index...")

# # #         self.chunks = []

# # #         with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
# # #             for line in f:
# # #                 if line.strip():
# # #                     self.chunks.append(json.loads(line))

# # #         self.embeddings = np.load(VECTORS_FILE)

# # #         self.metadata = []

# # #         with open(METADATA_FILE, "r", encoding="utf-8") as f:
# # #             for line in f:
# # #                 if line.strip():
# # #                     self.metadata.append(json.loads(line))

# # #         if not (
# # #             len(self.chunks) == len(self.embeddings) == len(self.metadata)
# # #         ):
# # #             raise ValueError(
# # #                 "Index mismatch: chunks, embeddings, and metadata must have "
# # #                 "the same number of entries. Regenerate the index."
# # #             )

# # #         print("Loading sentence-transformers embedding model...")

# # #         self.embed_model = SentenceTransformer(
# # #             EMBEDDING_MODEL_NAME,
# # #             device=device
# # #         )

# # #         print("Building BM25 index...")

# # #         corpus = [
# # #             tokenize(chunk["text"])
# # #             for chunk in self.chunks
# # #         ]

# # #         self.valid_indices = [
# # #             i for i, tokens in enumerate(corpus) if tokens
# # #         ]

# # #         valid_corpus = [
# # #             corpus[i]
# # #             for i in self.valid_indices
# # #         ]

# # #         self.bm25 = BM25Okapi(valid_corpus)

# # #         print(
# # #             f"Retriever initialized with {len(self.chunks)} chunks."
# # #         )

# # #     def retrieve_hybrid_linear_candidates(
# # #         self,
# # #         query,
# # #         candidate_k=RERANK_CANDIDATE_K,
# # #         alpha=0.5,
# # #         exact_match_boost=True
# # #     ):
# # #         """
# # #         Generate hybrid-linear candidate scores and optionally apply
# # #         the exact-match boost before selecting the candidate pool.
# # #         """

# # #         # Dense semantic similarity.
# # #         query_vec = self.embed_model.encode(
# # #             query,
# # #             normalize_embeddings=True,
# # #             convert_to_numpy=True
# # #         )

# # #         similarities = self.embeddings @ query_vec

# # #         dense_min = np.min(similarities)
# # #         dense_max = np.max(similarities)

# # #         dense_norm = (
# # #             (similarities - dense_min)
# # #             / (dense_max - dense_min + 1e-9)
# # #         )

# # #         # BM25 lexical scores.
# # #         tokens = tokenize(query)

# # #         sparse_norm = np.zeros(
# # #             len(self.chunks),
# # #             dtype=np.float32
# # #         )

# # #         if tokens:
# # #             scores = self.bm25.get_scores(tokens)

# # #             sparse_min = np.min(scores)
# # #             sparse_max = np.max(scores)

# # #             normalized_scores = (
# # #                 (scores - sparse_min)
# # #                 / (sparse_max - sparse_min + 1e-9)
# # #             )

# # #             for c_idx, pos in enumerate(self.valid_indices):
# # #                 sparse_norm[pos] = normalized_scores[c_idx]

# # #         # Hybrid-linear score fusion.
# # #         fused_scores = (
# # #             alpha * dense_norm
# # #             + (1.0 - alpha) * sparse_norm
# # #         )

# # #         # Ablation 5: apply exact-match boost before candidate selection.
# # #         if exact_match_boost:
# # #             terms = extract_exact_match_terms(query)

# # #             if terms:
# # #                 for idx, chunk in enumerate(self.chunks):
# # #                     boost = calculate_exact_match_boost(
# # #                         query,
# # #                         chunk.get("text", "")
# # #                     )
# # #                     fused_scores[idx] += boost

# # #         ranked_indices = np.argsort(fused_scores)[::-1]

# # #         candidates = []
# # #         doc_counts = {}

# # #         # Select candidates with the existing document diversity constraint.
# # #         for idx in ranked_indices:
# # #             idx = int(idx)
# # #             doc_id = self.metadata[idx].get("document_id", str(idx))

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             candidates.append(self.chunks[idx])

# # #             if len(candidates) >= candidate_k:
# # #                 break

# # #         return candidates


# # # # --------------------------------------------------
# # # # Cross-Encoder Reranker
# # # # --------------------------------------------------

# # # class DocumentReranker:
# # #     def __init__(self, device):
# # #         print(
# # #             f"Loading cross-encoder reranker "
# # #             f"({RERANKER_MODEL_NAME}) on {device}..."
# # #         )

# # #         self.model = CrossEncoder(
# # #             RERANKER_MODEL_NAME,
# # #             device=device
# # #         )

# # #         print("Cross-encoder reranker loaded.")

# # #     def rerank(self, question, candidate_chunks, top_k=5):
# # #         """Rerank passages using cross-encoder relevance scores."""

# # #         if not candidate_chunks:
# # #             return []

# # #         pairs = [
# # #             (question, chunk.get("text", ""))
# # #             for chunk in candidate_chunks
# # #         ]

# # #         scores = self.model.predict(
# # #             pairs,
# # #             show_progress_bar=False
# # #         )

# # #         ranked = sorted(
# # #             zip(scores, candidate_chunks),
# # #             key=lambda item: float(item[0]),
# # #             reverse=True
# # #         )

# # #         results = []
# # #         doc_counts = {}

# # #         for score, chunk in ranked:
# # #             doc_id = (
# # #                 chunk.get("document_id")
# # #                 or chunk.get("url")
# # #                 or chunk.get("source")
# # #                 or chunk.get("id")
# # #                 or chunk.get("title")
# # #                 or str(id(chunk))
# # #             )

# # #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# # #                 continue

# # #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# # #             results.append(chunk)

# # #             if len(results) >= top_k:
# # #                 break

# # #         return results


# # # # --------------------------------------------------
# # # # Reader / Generator
# # # # --------------------------------------------------

# # # class DocumentReader:
# # #     def __init__(self, model_name, device):
# # #         self.device = device

# # #         print(
# # #             f"Loading Reader LLM ({model_name}) on {device}..."
# # #         )

# # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# # #         dtype = (
# # #             torch.float16
# # #             if device in ("cuda", "mps")
# # #             else torch.float32
# # #         )

# # #         self.model = AutoModelForCausalLM.from_pretrained(
# # #             model_name,
# # #             torch_dtype=dtype
# # #         ).to(device)

# # #         self.model.eval()

# # #         print("Reader LLM successfully loaded.")

# # #     def answer_question(self, question, context_chunks=None):
# # #         if context_chunks:
# # #             context_text = "\n\n".join(
# # #                 f"[Document: {chunk.get('title', 'Doc')}]\n"
# # #                 f"{chunk['text']}"
# # #                 for chunk in context_chunks
# # #             )

# # #             # Updated prompt from Ablation 2.
# # #             system_prompt = (
# # #                 "You are a precise, evidence-grounded question-answering system. "
# # #                 "Answer the question using only facts supported by the supplied "
# # #                 "context passages. Do not use outside knowledge or guess. "
# # #                 "First identify the exact entity, attribute, and relationship "
# # #                 "requested by the question. Do not confuse similar people, "
# # #                 "teams, artworks, events, dates, jersey numbers, identifiers, or amounts. "

# # #                 "CMOA-SPECIFIC INSTRUCTIONS: CMOA refers to the Carnegie Museum "
# # #                 "of Art. When a question mentions CMOA, Carnegie Museum of Art, "
# # #                 "or asks about an artwork in its collection, prioritize relevant "
# # #                 "passages from the CMOA collection. Look for the exact artwork "
# # #                 "title, artist name, accession number, or other identifying "
# # #                 "information in the question. For structured artwork records, "
# # #                 "match each requested attribute to the correct artwork. The title, "
# # #                 "artist, nationality, creation date, medium, classification, "
# # #                 "accession number, and size belong to the specific record in which "
# # #                 "they appear. Do not take an attribute from a different artwork "
# # #                 "merely because it appears in the same passage. If multiple CMOA "
# # #                 "records are present, select the record that best matches the "
# # #                 "entity in the question. Use other sources only when they contain "
# # #                 "relevant supporting evidence. "

# # #                 "Copy names, numbers, dates, and identifiers exactly as written "
# # #                 "in the context. "
# # #                 "For questions asking for a name, number, date, location, or "
# # #                 "other short fact, return only the shortest answer that fully "
# # #                 "answers the question. Do not add an explanation, introductory "
# # #                 "phrase, or unrelated detail. "
# # #                 "For why or how questions, answer in one concise sentence. "
# # #                 "If the context does not contain enough evidence to answer, "
# # #                 "return exactly: INSUFFICIENT EVIDENCE. "
# # #                 "Do not infer missing facts from a nearby passage or a different "
# # #                 "entity. Do not repeat the question."
# # #             )

# # #             user_prompt = (
# # #                 "Use the following passages as the only source of evidence. "
# # #                 "The passages may contain irrelevant information, so select "
# # #                 "only evidence relevant to the exact question.\n\n"
# # #                 f"Context passages:\n{context_text}\n\n"
# # #                 f"Question: {question}\n\n"
# # #                 "Answer with only the requested fact or INSUFFICIENT EVIDENCE:"
# # #             )

# # #         else:
# # #             system_prompt = (
# # #                 "You are a factual question-answering system. "
# # #                 "Answer concisely using internal knowledge."
# # #             )

# # #             user_prompt = (
# # #                 f"Question: {question}\n"
# # #                 "Concise answer:"
# # #             )

# # #         messages = [
# # #             {"role": "system", "content": system_prompt},
# # #             {"role": "user", "content": user_prompt}
# # #         ]

# # #         prompt_str = self.tokenizer.apply_chat_template(
# # #             messages,
# # #             tokenize=False,
# # #             add_generation_prompt=True
# # #         )

# # #         inputs = self.tokenizer(
# # #             prompt_str,
# # #             return_tensors="pt"
# # #         ).to(self.device)

# # #         with torch.no_grad():
# # #             outputs = self.model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=96,
# # #                 do_sample=False,
# # #                 pad_token_id=self.tokenizer.eos_token_id,
# # #                 eos_token_id=self.tokenizer.eos_token_id
# # #             )

# # #         raw_answer = self.tokenizer.decode(
# # #             outputs[0][inputs.input_ids.shape[1]:],
# # #             skip_special_tokens=True
# # #         )

# # #         return clean_generated_answer(raw_answer)


# # # # --------------------------------------------------
# # # # Main Generation Pipeline
# # # # --------------------------------------------------

# # # def main():
# # #     parser = argparse.ArgumentParser(
# # #         description=(
# # #             "RAG Answer Generation - "
# # #             "Ablation 5: Exact-Match Boost + Reranking"
# # #         )
# # #     )

# # #     parser.add_argument(
# # #         "--model",
# # #         type=str,
# # #         default=READER_MODEL_NAME,
# # #         help="Hugging Face reader model ID"
# # #     )

# # #     parser.add_argument(
# # #         "--input",
# # #         type=str,
# # #         default=str(DEFAULT_INPUT_FILE),
# # #         help="Path to the evaluation questions JSON file"
# # #     )

# # #     parser.add_argument(
# # #         "--output",
# # #         type=str,
# # #         default=None,
# # #         help="Optional output JSON path"
# # #     )

# # #     parser.add_argument(
# # #         "--top_k",
# # #         type=int,
# # #         default=5,
# # #         help="Number of reranked chunks supplied to the reader"
# # #     )

# # #     parser.add_argument(
# # #         "--candidate_k",
# # #         type=int,
# # #         default=RERANK_CANDIDATE_K,
# # #         help="Number of hybrid-linear candidates to rerank"
# # #     )

# # #     parser.add_argument(
# # #         "--andrewid",
# # #         type=str,
# # #         default=None,
# # #         help="Optional Andrew ID for leaderboard submission"
# # #     )

# # #     parser.add_argument(
# # #         "--max_questions",
# # #         type=int,
# # #         default=None,
# # #         help="Optional question limit for quick testing"
# # #     )

# # #     args = parser.parse_args()

# # #     device = get_device()

# # #     output_path = (
# # #         Path(args.output)
# # #         if args.output
# # #         else DEFAULT_OUTPUT_DIR / "leaderboard_5.json"
# # #     )

# # #     output_path.parent.mkdir(
# # #         parents=True,
# # #         exist_ok=True
# # #     )

# # #     with open(args.input, "r", encoding="utf-8") as f:
# # #         data = json.load(f)

# # #     if args.max_questions is not None:
# # #         data = data[:args.max_questions]

# # #     print(f"Loaded {len(data)} questions from {args.input}")
# # #     print("Ablation 5: exact-match boost enabled; reranking enabled.")
# # #     print(f"Candidate pool: {args.candidate_k}")
# # #     print(f"Final context size: {args.top_k}")
# # #     print(f"Output file: {output_path}")

# # #     retriever = DocumentRetriever(device)
# # #     reranker = DocumentReranker(device)
# # #     reader = DocumentReader(args.model, device)

# # #     predictions = {}

# # #     if args.andrewid:
# # #         predictions["andrewid"] = args.andrewid

# # #     print(
# # #         f"\nGenerating answers for {len(data)} questions..."
# # #     )

# # #     for idx, item in enumerate(data, start=1):
# # #         question_id = str(item.get("id", idx))
# # #         question = item.get("question", "")

# # #         # Stage 1: Hybrid-linear retrieval with exact-match boost.
# # #         candidates = retriever.retrieve_hybrid_linear_candidates(
# # #             question,
# # #             candidate_k=args.candidate_k,
# # #             alpha=0.5,
# # #             exact_match_boost=True
# # #         )

# # #         # Stage 2: Cross-encoder reranking.
# # #         chunks = reranker.rerank(
# # #             question,
# # #             candidates,
# # #             top_k=args.top_k
# # #         )

# # #         # Stage 3: Answer generation with the Ablation 2 prompt.
# # #         answer = reader.answer_question(
# # #             question,
# # #             context_chunks=chunks
# # #         )

# # #         predictions[question_id] = answer

# # #         if idx % 25 == 0 or idx == len(data):
# # #             print(
# # #                 f"[{idx}/{len(data)}] "
# # #                 f"Q: {question[:50]}... -> A: {answer}"
# # #             )

# # #     with open(output_path, "w", encoding="utf-8") as f:
# # #         json.dump(
# # #             predictions,
# # #             f,
# # #             indent=2,
# # #             ensure_ascii=False
# # #         )

# # #     print(
# # #         f"\nGeneration complete! Saved {len(data)} answers to: "
# # #         f"{output_path}"
# # #     )


# # # if __name__ == "__main__":
# # #     main()
# # import argparse
# # import json
# # import re
# # from pathlib import Path

# # import numpy as np
# # import torch
# # from rank_bm25 import BM25Okapi
# # from sentence_transformers import SentenceTransformer
# # from transformers import (
# #     AutoModelForCausalLM,
# #     AutoTokenizer,
# #     BitsAndBytesConfig,
# # )


# # # --------------------------------------------------
# # # Configuration & Paths
# # # --------------------------------------------------

# # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
# # VECTORS_FILE = PROJECT_DIR / "data" / "embeddings" / "vectors.npy"
# # METADATA_FILE = PROJECT_DIR / "data" / "embeddings" / "metadata.jsonl"
# # DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "evaluation" / "private_data.json"
# # DEFAULT_OUTPUT_DIR = PROJECT_DIR / "system_outputs"

# # EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # READER_MODEL_NAME = "Qwen/Qwen3-8B"

# # RRF_K = 60
# # MAX_CHUNKS_PER_DOC = 2


# # # --------------------------------------------------
# # # BM25 Tokenization
# # # --------------------------------------------------

# # def tokenize(text):
# #     return re.findall(
# #         r"\b[\w]+(?:['’-][\w]+)*\b",
# #         text.lower()
# #     )


# # # --------------------------------------------------
# # # Post-processing to ensure concise answers for SQuAD F1
# # # --------------------------------------------------

# # def clean_generated_answer(text):
# #     """Strip conversational filler phrases to maximize token precision and F1."""
# #     if not text:
# #         return ""

# #     text = text.strip()

# #     # Remove markdown formatting
# #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# #     text = re.sub(r'^"|"$', "", text).strip()

# #     # Remove common conversational preambles
# #     patterns = [
# #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# #         r"^the answer is[:\s]*",
# #         r"^the correct answer is[:\s]*",
# #         r"^sure[,!]?\s*",
# #         r"^in the (?:provided )?context[,:]?\s*",
# #         r"^from the (?:provided )?text[,:]?\s*",
# #     ]

# #     for pat in patterns:
# #         text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()

# #     # Rejoin numbers with dots (e.g. accession numbers like "62. 19. 2" -> "62.19.2")
# #     for _ in range(3):
# #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)

# #     # Remove trailing period if it is a short phrase/entity
# #     if len(text.split()) <= 5 and text.endswith("."):
# #         text = text[:-1].strip()

# #     return text


# # # --------------------------------------------------
# # # Retrieval Components
# # # --------------------------------------------------

# # class DocumentRetriever:
# #     def __init__(self, device):
# #         print("Loading chunks and embedding index...")

# #         self.chunks = []
# #         with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
# #             for line in f:
# #                 if line.strip():
# #                     self.chunks.append(json.loads(line))

# #         self.embeddings = np.load(VECTORS_FILE)

# #         self.metadata = []
# #         with open(METADATA_FILE, "r", encoding="utf-8") as f:
# #             for line in f:
# #                 if line.strip():
# #                     self.metadata.append(json.loads(line))

# #         if not (
# #             len(self.chunks) == len(self.embeddings) == len(self.metadata)
# #         ):
# #             raise ValueError(
# #                 "Index mismatch: chunks, embeddings, and metadata must have "
# #                 "the same number of entries. Regenerate the index."
# #             )

# #         print("Loading sentence-transformers embedding model...")

# #         # Explicitly place the embedding model on the selected device.
# #         self.embed_model = SentenceTransformer(
# #             EMBEDDING_MODEL_NAME,
# #             device=device
# #         )

# #         print("Building BM25 index...")
# #         corpus = [tokenize(c["text"]) for c in self.chunks]
# #         self.valid_indices = [
# #             i for i, tokens in enumerate(corpus) if tokens
# #         ]
# #         valid_corpus = [corpus[i] for i in self.valid_indices]
# #         self.bm25 = BM25Okapi(valid_corpus)

# #         print(f"Retriever initialized with {len(self.chunks)} chunks.")

# #     def retrieve_dense(self, query, top_k=5):
# #         query_vec = self.embed_model.encode(
# #             query,
# #             normalize_embeddings=True,
# #             convert_to_numpy=True
# #         )

# #         sims = self.embeddings @ query_vec
# #         ranked_indices = np.argsort(sims)[::-1]

# #         results = []
# #         doc_counts = {}

# #         for idx in ranked_indices:
# #             idx = int(idx)
# #             doc_id = self.metadata[idx].get("document_id", str(idx))

# #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# #                 continue

# #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# #             results.append(self.chunks[idx])

# #             if len(results) >= top_k:
# #                 break

# #         return results

# #     def retrieve_sparse(self, query, top_k=5):
# #         tokens = tokenize(query)

# #         if not tokens:
# #             return []

# #         scores = self.bm25.get_scores(tokens)
# #         ranked_positions = np.argsort(scores)[::-1]

# #         results = []
# #         doc_counts = {}

# #         for pos in ranked_positions:
# #             idx = self.valid_indices[int(pos)]
# #             doc_id = self.metadata[idx].get("document_id", str(idx))

# #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# #                 continue

# #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# #             results.append(self.chunks[idx])

# #             if len(results) >= top_k:
# #                 break

# #         return results

# #     def retrieve_hybrid(self, query, top_k=5, candidate_k=50):
# #         # Dense ranking
# #         query_vec = self.embed_model.encode(
# #             query,
# #             normalize_embeddings=True,
# #             convert_to_numpy=True
# #         )

# #         sims = self.embeddings @ query_vec
# #         dense_ranked = np.argsort(sims)[::-1][:candidate_k]

# #         # Sparse ranking
# #         tokens = tokenize(query)
# #         sparse_ranked = []

# #         if tokens:
# #             scores = self.bm25.get_scores(tokens)
# #             sparse_positions = np.argsort(scores)[::-1][:candidate_k]

# #             sparse_ranked = [
# #                 self.valid_indices[int(pos)]
# #                 for pos in sparse_positions
# #             ]

# #         # Reciprocal Rank Fusion
# #         rrf_scores = {}

# #         for rank, idx in enumerate(dense_ranked, start=1):
# #             idx = int(idx)
# #             rrf_scores[idx] = (
# #                 rrf_scores.get(idx, 0.0)
# #                 + 1.0 / (RRF_K + rank)
# #             )

# #         for rank, idx in enumerate(sparse_ranked, start=1):
# #             rrf_scores[idx] = (
# #                 rrf_scores.get(idx, 0.0)
# #                 + 1.0 / (RRF_K + rank)
# #             )

# #         ranked_indices = sorted(
# #             rrf_scores.keys(),
# #             key=lambda i: rrf_scores[i],
# #             reverse=True
# #         )

# #         results = []
# #         doc_counts = {}

# #         for idx in ranked_indices:
# #             doc_id = self.metadata[idx].get("document_id", str(idx))

# #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# #                 continue

# #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# #             results.append(self.chunks[idx])

# #             if len(results) >= top_k:
# #                 break

# #         return results

# #     def retrieve_hybrid_linear(self, query, top_k=5, alpha=0.5):
# #         # Dense ranking
# #         query_vec = self.embed_model.encode(
# #             query,
# #             normalize_embeddings=True,
# #             convert_to_numpy=True
# #         )

# #         sims = self.embeddings @ query_vec

# #         d_min, d_max = np.min(sims), np.max(sims)
# #         dense_norm = (sims - d_min) / (d_max - d_min + 1e-9)

# #         # Sparse ranking
# #         tokens = tokenize(query)
# #         sparse_norm = np.zeros(
# #             len(self.chunks),
# #             dtype=np.float32
# #         )

# #         if tokens:
# #             scores = self.bm25.get_scores(tokens)

# #             s_min, s_max = np.min(scores), np.max(scores)
# #             norm_scores = (
# #                 (scores - s_min) / (s_max - s_min + 1e-9)
# #             )

# #             for c_idx, pos in enumerate(self.valid_indices):
# #                 sparse_norm[pos] = norm_scores[c_idx]

# #         # Linear score fusion
# #         fused_scores = (
# #             alpha * dense_norm
# #             + (1.0 - alpha) * sparse_norm
# #         )

# #         ranked_indices = np.argsort(fused_scores)[::-1]

# #         results = []
# #         doc_counts = {}

# #         for idx in ranked_indices:
# #             idx = int(idx)
# #             doc_id = self.metadata[idx].get("document_id", str(idx))

# #             if doc_counts.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
# #                 continue

# #             doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
# #             results.append(self.chunks[idx])

# #             if len(results) >= top_k:
# #                 break

# #         return results


# # # --------------------------------------------------
# # # Reader / Generator Component
# # # --------------------------------------------------

# # class DocumentReader:
# #     def __init__(self, model_name, device):
# #         self.device = device

# #         print(f"Loading Reader LLM ({model_name}) on {device}...")

# #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# #         if device == "cuda":
# #             quantization_config = BitsAndBytesConfig(
# #                 load_in_4bit=True,
# #                 bnb_4bit_quant_type="nf4",
# #                 bnb_4bit_compute_dtype=torch.float16,
# #                 bnb_4bit_use_double_quant=True,
# #             )

# #             self.model = AutoModelForCausalLM.from_pretrained(
# #                 model_name,
# #                 torch_dtype=torch.float16,
# #                 quantization_config=quantization_config,
# #                 device_map="auto",
# #             )

# #         else:
# #             if device in ("cuda", "mps"):
# #                 dtype = torch.float16
# #             else:
# #                 dtype = torch.float32

# #             self.model = AutoModelForCausalLM.from_pretrained(
# #                 model_name,
# #                 torch_dtype=dtype
# #             ).to(device)

# #         self.model.eval()
# #         print("Reader LLM successfully loaded.")

# #     def answer_question(self, question, context_chunks=None):
# #         if context_chunks:
# #             context_text = "\n\n".join(
# #                 f"[Document: {c.get('title', 'Doc')}]\n{c['text']}"
# #                 for c in context_chunks
# #             )

# #             system_prompt = (
# #                 "You are a precise, evidence-grounded question-answering system. "
# #                 "Use only facts explicitly supported by the supplied context. "
# #                 "Identify the exact entity and relation asked about; do not "
# #                 "substitute a nearby person, jersey number, team, event, or date. "
# #                 "Copy names, numbers, dates, identifiers, and amounts exactly "
# #                 "as written in the context. "
# #                 "For a question asking for a name, number, date, or short fact, "
# #                 "return only that value. For a why/how question, use one concise "
# #                 "sentence. Stop after one complete sentence unless more is "
# #                 "essential to answer the question. "
# #                 "If the context does not establish the answer, give the best "
# #                 "supported partial answer. Use INSUFFICIENT EVIDENCE only when "
# #                 "no reliable answer can be derived from the context. "
# #                 "Do not use outside knowledge or invent missing details."
# #             )

# #             user_prompt = (
# #                 "Context passages:\n"
# #                 f"{context_text}\n\n"
# #                 f"Question: {question}\n"
# #                 "Answer:"
# #             )

# #         else:
# #             system_prompt = (
# #                 "You are a factual question-answering system. "
# #                 "Answer concisely using internal knowledge."
# #             )
# #             user_prompt = f"Question: {question}\nConcise answer:"

# #         messages = [
# #             {"role": "system", "content": system_prompt},
# #             {"role": "user", "content": user_prompt}
# #         ]

# #         prompt_str = self.tokenizer.apply_chat_template(
# #             messages,
# #             tokenize=False,
# #             add_generation_prompt=True
# #         )

# #         inputs = self.tokenizer(
# #             prompt_str,
# #             return_tensors="pt"
# #         ).to(self.device)

# #         with torch.no_grad():
# #             outputs = self.model.generate(
# #                 **inputs,
# #                 max_new_tokens=96,
# #                 do_sample=False,
# #                 pad_token_id=self.tokenizer.eos_token_id,
# #                 eos_token_id=self.tokenizer.eos_token_id
# #             )

# #         raw_answer = self.tokenizer.decode(
# #             outputs[0][inputs.input_ids.shape[1]:],
# #             skip_special_tokens=True
# #         )

# #         return clean_generated_answer(raw_answer)


# # # --------------------------------------------------
# # # Main Generation Pipeline
# # # --------------------------------------------------

# # def main():
# #     parser = argparse.ArgumentParser(
# #         description="RAG Answer Generation"
# #     )

# #     parser.add_argument(
# #         "--model",
# #         type=str,
# #         default=READER_MODEL_NAME,
# #         help="Hugging Face reader model ID (verify course release-date and license rules)"
# #     )

# #     parser.add_argument(
# #         "--mode",
# #         choices=[
# #             "hybrid",
# #             "hybrid_linear",
# #             "dense",
# #             "sparse",
# #             "closed_book"
# #         ],
# #         default="hybrid_linear",
# #         help="Retrieval mode"
# #     )

# #     parser.add_argument(
# #         "--input",
# #         type=str,
# #         default=str(DEFAULT_INPUT_FILE),
# #         help="Path to questions input JSON file"
# #     )

# #     parser.add_argument(
# #         "--output",
# #         type=str,
# #         default=None,
# #         help="Path to output JSON file"
# #     )

# #     parser.add_argument(
# #         "--top_k",
# #         type=int,
# #         default=5,
# #         help="Number of retrieved chunks to provide as context"
# #     )

# #     parser.add_argument(
# #         "--andrewid",
# #         type=str,
# #         default=None,
# #         help="If provided, output formatted for public leaderboard submission"
# #     )

# #     parser.add_argument(
# #         "--max_questions",
# #         type=int,
# #         default=None,
# #         help="Optional limit for rapid testing"
# #     )

# #     args = parser.parse_args()

# #     # Prefer CUDA, then Apple Silicon MPS, then CPU.
# #     if torch.cuda.is_available():
# #         device = "cuda"
# #     elif torch.backends.mps.is_available():
# #         device = "mps"
# #     else:
# #         device = "cpu"

# #     print(
# #         f"Executing RAG generation pipeline in [{args.mode}] mode "
# #         f"on {device}"
# #     )

# #     if device == "cuda":
# #         print(f"GPU: {torch.cuda.get_device_name(0)}")

# #     # Use a distinct output name for the first baseline experiment.
# #     output_path = (
# #         Path(args.output)
# #         if args.output
# #         else DEFAULT_OUTPUT_DIR / "leaderboard_1_.json"
# #     )

# #     output_path.parent.mkdir(parents=True, exist_ok=True)

# #     with open(args.input, "r", encoding="utf-8") as f:
# #         data = json.load(f)

# #     if args.max_questions is not None:
# #         data = data[:args.max_questions]

# #     print(f"Loaded {len(data)} questions from {args.input}")

# #     retriever = None

# #     if args.mode != "closed_book":
# #         retriever = DocumentRetriever(device)

# #     reader = DocumentReader(args.model, device)

# #     predictions = {}

# #     if args.andrewid:
# #         predictions["andrewid"] = args.andrewid

# #     print(f"\nGenerating answers for {len(data)} questions...")

# #     for idx, item in enumerate(data, start=1):
# #         q_id = str(item.get("id", idx))
# #         question = item.get("question", "")

# #         chunks = None

# #         if args.mode == "hybrid":
# #             chunks = retriever.retrieve_hybrid(
# #                 question,
# #                 top_k=args.top_k
# #             )

# #         elif args.mode == "hybrid_linear":
# #             chunks = retriever.retrieve_hybrid_linear(
# #                 question,
# #                 top_k=args.top_k
# #             )

# #         elif args.mode == "dense":
# #             chunks = retriever.retrieve_dense(
# #                 question,
# #                 top_k=args.top_k
# #             )

# #         elif args.mode == "sparse":
# #             chunks = retriever.retrieve_sparse(
# #                 question,
# #                 top_k=args.top_k
# #             )

# #         answer = reader.answer_question(
# #             question,
# #             context_chunks=chunks
# #         )

# #         predictions[q_id] = answer

# #         if idx % 25 == 0 or idx == len(data):
# #             print(
# #                 f"[{idx}/{len(data)}] "
# #                 f"Q: {question[:50]}... -> A: {answer}"
# #             )

# #     with open(output_path, "w", encoding="utf-8") as f:
# #         json.dump(
# #             predictions,
# #             f,
# #             indent=2,
# #             ensure_ascii=False
# #         )

# #     print(
# #         f"\nGeneration complete! Saved {len(data)} answers to: "
# #         f"{output_path}"
# #     )


# # if __name__ == "__main__":
# #     main()