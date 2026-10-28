# # # # """Generate answers with Qwen3-8B using precomputed retrieval results.

# # # # This script deliberately does not run retrieval. It consumes the saved sparse
# # # # retrieval results so the reader-model comparison uses exactly the same passages.
# # # # """

# # # # import argparse
# # # # import json
# # # # import re
# # # # from pathlib import Path

# # # # import torch
# # # # from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# # # # PROJECT_DIR = Path(__file__).resolve().parent.parent
# # # # DEFAULT_INPUT = PROJECT_DIR / "results" / "sparse_results.json"
# # # # DEFAULT_OUTPUT = PROJECT_DIR / "system_outputs" / "system_output_qwen3_8b_sparse.json"
# # # # MODEL_NAME = "Qwen/Qwen3-8B"


# # # # def clean_generated_answer(text):
# # # #     if not text:
# # # #         return ""
# # # #     text = text.strip()
# # # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # # #     text = re.sub(r'^"|"$', "", text).strip()
# # # #     patterns = [
# # # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # # #         r"^the answer is[:\s]*",
# # # #         r"^the correct answer is[:\s]*",
# # # #         r"^sure[,!]??\s*",
# # # #         r"^in the (?:provided )?context[,:]?\s*",
# # # #         r"^from the (?:provided )?text[,:]?\s*",
# # # #     ]
# # # #     for pattern in patterns:
# # # #         text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
# # # #     for _ in range(3):
# # # #         text = re.sub(r"(\d+)\.\s+(\d+)", r"\1.\2", text)
# # # #     if len(text.split()) <= 5 and text.endswith("."):
# # # #         text = text[:-1].strip()
# # # #     return text


# # # # class DocumentReader:
# # # #     def __init__(self, model_name):
# # # #         if not torch.cuda.is_available():
# # # #             raise RuntimeError(
# # # #                 "This Qwen3-8B test is configured for a CUDA GPU with 4-bit loading. "
# # # #                 "In Colab, select Runtime > Change runtime type > T4 GPU, then rerun."
# # # #             )

# # # #         print(f"Loading {model_name} in 4-bit on {torch.cuda.get_device_name(0)}...")
# # # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)
# # # #         quantization_config = BitsAndBytesConfig(
# # # #             load_in_4bit=True,
# # # #             bnb_4bit_quant_type="nf4",
# # # #             bnb_4bit_compute_dtype=torch.float16,
# # # #             bnb_4bit_use_double_quant=True,
# # # #         )
# # # #         self.model = AutoModelForCausalLM.from_pretrained(
# # # #             model_name,
# # # #             torch_dtype=torch.float16,
# # # #             quantization_config=quantization_config,
# # # #             device_map="auto",
# # # #         )
# # # #         self.model.eval()
# # # #         print("Model loaded.")

# # # #     def answer_question(self, question, context_chunks):
# # # #         context_text = "\n\n".join(
# # # #             f"[Document: {chunk.get('title', 'Doc')}]\n{chunk.get('text', '')}"
# # # #             for chunk in context_chunks
# # # #         )

# # # #         system_prompt = (
# # # #             "You are a precise, evidence-grounded question-answering system. "
# # # #             "Use only facts explicitly supported by the supplied context. "
# # # #             "Identify the exact entity and relation asked about; do not "
# # # #             "substitute a nearby person, jersey number, team, event, or date. "
# # # #             "Copy names, numbers, dates, identifiers, and amounts exactly "
# # # #             "as written in the context. "
# # # #             "For a question asking for a name, number, date, or short fact, "
# # # #             "return only that value. For a why/how question, use one concise "
# # # #             "sentence. Stop after one complete sentence unless more is "
# # # #             "essential to answer the question. "
# # # #             "If the context does not establish the answer, give the best "
# # # #             "supported partial answer. Use INSUFFICIENT EVIDENCE only when "
# # # #             "no reliable answer can be derived from the context. "
# # # #             "Do not use outside knowledge or invent missing details."
# # # #         )
# # # #         user_prompt = (
# # # #             "Context passages:\n"
# # # #             f"{context_text}\n\n"
# # # #             f"Question: {question}\n"
# # # #             "Answer:"
# # # #         )
# # # #         messages = [
# # # #             {"role": "system", "content": system_prompt},
# # # #             {"role": "user", "content": user_prompt},
# # # #         ]
# # # #         prompt = self.tokenizer.apply_chat_template(
# # # #             messages,
# # # #             tokenize=False,
# # # #             add_generation_prompt=True,
# # # #             enable_thinking=False,
# # # #         )
# # # #         inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
# # # #         with torch.inference_mode():
# # # #             output_ids = self.model.generate(
# # # #                 **inputs,
# # # #                 max_new_tokens=96,
# # # #                 do_sample=False,
# # # #                 pad_token_id=self.tokenizer.eos_token_id,
# # # #                 eos_token_id=self.tokenizer.eos_token_id,
# # # #             )
# # # #         answer_ids = output_ids[0][inputs.input_ids.shape[1]:]
# # # #         raw_answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
# # # #         return clean_generated_answer(raw_answer)


# # # # def main():
# # # #     parser = argparse.ArgumentParser()
# # # #     parser.add_argument("--model", default=MODEL_NAME)
# # # #     parser.add_argument("--input", default=str(DEFAULT_INPUT))
# # # #     parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
# # # #     parser.add_argument("--max_questions", type=int, default=None)
# # # #     args = parser.parse_args()

# # # #     with open(args.input, "r", encoding="utf-8") as f:
# # # #         retrieval_results = json.load(f)
# # # #     if args.max_questions is not None:
# # # #         retrieval_results = retrieval_results[:args.max_questions]

# # # #     print(f"Loaded {len(retrieval_results)} saved retrieval records from {args.input}")
# # # #     reader = DocumentReader(args.model)
# # # #     predictions = {}

# # # #     for index, item in enumerate(retrieval_results, start=1):
# # # #         question_id = str(item.get("id", index))
# # # #         question = item.get("question", "")
# # # #         chunks = item.get("retrieved_chunks", [])[:5]
# # # #         answer = reader.answer_question(question, chunks)
# # # #         predictions[question_id] = answer
# # # #         if index % 10 == 0 or index == len(retrieval_results):
# # # #             print(f"[{index}/{len(retrieval_results)}] {question[:65]} -> {answer}")

# # # #     output_path = Path(args.output)
# # # #     output_path.parent.mkdir(parents=True, exist_ok=True)
# # # #     with open(output_path, "w", encoding="utf-8") as f:
# # # #         json.dump(predictions, f, indent=2, ensure_ascii=False)
# # # #     print(f"Saved {len(predictions)} predictions to {output_path}")


# # # # if __name__ == "__main__":
# # # #     main()


# # # """Generate answers with Qwen3-8B using precomputed retrieval results.

# # # This script deliberately does not run retrieval. It consumes the saved
# # # retrieval results so the reader-model comparison uses exactly the same passages.

# # # Reader-side changes in this version:
# # #   * duplicate chunks (identical text) are dropped before prompting
# # #   * questions that quote an artwork title get the exact-title record (if any
# # #     retrieved chunk contains it) pulled out and shown first; if no chunk has an
# # #     exact-title record, the model is told so, which stops near-title guesses
# # #   * the prompt tells the model not to answer from a different date/entity
# # #   * abstention-style answers are normalized to INSUFFICIENT EVIDENCE
# # #   * the "1. 5" -> "1.5" regex was removed (it could corrupt dates/lists)

# # # NOT handled here (must be done in the retrieval step, because retrieval is
# # # precomputed): normalizing en/em dashes to "-" in the query (corpus uses
# # # "2026-27"), and an exact-title index over the CMOA collection.
# # # """

# # # import argparse
# # # import json
# # # import re
# # # from pathlib import Path

# # # PROJECT_DIR = Path(__file__).resolve().parent.parent
# # # DEFAULT_INPUT = PROJECT_DIR / "results" / "sparse_results.json"
# # # DEFAULT_OUTPUT = PROJECT_DIR / "system_outputs" / "system_output_qwen3_8b_sparse.json"
# # # MODEL_NAME = "Qwen/Qwen3-8B"
# # # ABSTAIN = "INSUFFICIENT EVIDENCE"

# # # _QUOTE_MAP = str.maketrans({
# # #     "\u201c": '"', "\u201d": '"', "\u201e": '"',
# # #     "\u2018": "'", "\u2019": "'",
# # #     "\u2013": "-", "\u2014": "-",
# # # })


# # # # ---------------------------------------------------------------- text helpers
# # # def norm(text):
# # #     """Casefold, straighten quotes/dashes, collapse whitespace."""
# # #     text = (text or "").translate(_QUOTE_MAP).casefold()
# # #     return re.sub(r"\s+", " ", text).strip()


# # # def normalize_dashes(text):
# # #     """En/em dash -> hyphen (the corpus writes seasons as 2026-27)."""
# # #     return (text or "").replace("\u2013", "-").replace("\u2014", "-")


# # # def dedupe_chunks(chunks):
# # #     seen, out = set(), []
# # #     for chunk in chunks:
# # #         key = norm(chunk.get("text", ""))
# # #         if key in seen:
# # #             continue
# # #         seen.add(key)
# # #         out.append(chunk)
# # #     return out


# # # def extract_quoted_title(question):
# # #     """Return the text between the first and last double quote, or None."""
# # #     q = question.translate(_QUOTE_MAP)
# # #     first, last = q.find('"'), q.rfind('"')
# # #     if first == -1 or last <= first:
# # #         return None
# # #     title = q[first + 1:last].strip()
# # #     return title or None


# # # def split_records(text):
# # #     """Split a collection chunk into individual records."""
# # #     parts = re.split(r"\n-{3}\n|\n\n(?=Title: )", text)
# # #     return [p.strip() for p in parts if p.strip()]


# # # def find_exact_title_records(title, chunks):
# # #     """Records whose 'Title:' line equals the quoted title (case/quote-insensitive)."""
# # #     target = norm(title)
# # #     found = []
# # #     for chunk in chunks:
# # #         for record in split_records(chunk.get("text", "")):
# # #             match = re.search(r"^Title:\s*(.+)$", record, flags=re.MULTILINE)
# # #             if match and norm(match.group(1)) == target:
# # #                 body = re.sub(r"^Page: .*\n?", "", record).strip()
# # #                 if body not in found:
# # #                     found.append(body)
# # #     return found


# # # # ------------------------------------------------------------- answer cleanup
# # # _ABSTAIN_RE = re.compile(
# # #     r"(does not|doesn't|do not|did not|cannot|can't|not) "
# # #     r"(provide|specify|state|mention|contain|include|establish|say|list)"
# # #     r"|no (information|mention|evidence)|insufficient evidence|not (provided|specified|stated|mentioned)",
# # #     re.IGNORECASE,
# # # )


# # # def clean_generated_answer(text):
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
# # #         r"^sure[,!]??\s*",
# # #         r"^in the (?:provided )?context[,:]?\s*",
# # #         r"^from the (?:provided )?text[,:]?\s*",
# # #     ]
# # #     for pattern in patterns:
# # #         text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
# # #     if len(text.split()) <= 5 and text.endswith("."):
# # #         text = text[:-1].strip()
# # #     if _ABSTAIN_RE.search(text):
# # #         return ABSTAIN
# # #     return text


# # # # ------------------------------------------------------------------- prompting
# # # SYSTEM_PROMPT = (
# # #     "You are a precise, evidence-grounded question-answering system. "
# # #     "Use only facts explicitly supported by the supplied context. "
# # #     "Identify the exact entity and relation asked about; do not "
# # #     "substitute a nearby person, jersey number, team, event, building, "
# # #     "title, or date. If a passage gives a fact about a different date, "
# # #     "team, building, or title than the one asked about, ignore it, even "
# # #     "if it appears first. "
# # #     "Copy names, numbers, dates, identifiers, and amounts exactly "
# # #     "as written in the context. "
# # #     "For a question asking for a name, number, date, or short fact, "
# # #     "return only that value. For a why/how question, use one concise "
# # #     "sentence. Stop after one complete sentence unless more is "
# # #     "essential to answer the question. "
# # #     "If the context does not establish the answer, give the best "
# # #     "supported partial answer. Use INSUFFICIENT EVIDENCE only when "
# # #     "no reliable answer can be derived from the context. "
# # #     "Do not use outside knowledge or invent missing details."
# # # )


# # # def build_context(question, chunks):
# # #     blocks = []
# # #     title = extract_quoted_title(question)
# # #     if title and "carnegie museum of art" in norm(question):
# # #         records = find_exact_title_records(title, chunks)
# # #         if records:
# # #             blocks.append(
# # #                 "[Exact-title record(s) for \"%s\" - answer from these only]\n%s"
# # #                 % (title, "\n\n".join(records))
# # #             )
# # #         else:
# # #             blocks.append(
# # #                 "[Note: no record titled exactly \"%s\" appears in the passages "
# # #                 "below. Do not answer from a similarly named work; if no exact "
# # #                 "match exists, answer INSUFFICIENT EVIDENCE.]" % title
# # #             )
# # #     for chunk in chunks:
# # #         blocks.append(
# # #             f"[Document: {chunk.get('title', 'Doc')}]\n{chunk.get('text', '')}"
# # #         )
# # #     return "\n\n".join(blocks)


# # # class DocumentReader:
# # #     def __init__(self, model_name):
# # #         import torch
# # #         from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# # #         if not torch.cuda.is_available():
# # #             raise RuntimeError(
# # #                 "This Qwen3-8B test is configured for a CUDA GPU with 4-bit loading. "
# # #                 "In Colab, select Runtime > Change runtime type > T4 GPU, then rerun."
# # #             )

# # #         self.torch = torch
# # #         print(f"Loading {model_name} in 4-bit on {torch.cuda.get_device_name(0)}...")
# # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)
# # #         quantization_config = BitsAndBytesConfig(
# # #             load_in_4bit=True,
# # #             bnb_4bit_quant_type="nf4",
# # #             bnb_4bit_compute_dtype=torch.float16,
# # #             bnb_4bit_use_double_quant=True,
# # #         )
# # #         self.model = AutoModelForCausalLM.from_pretrained(
# # #             model_name,
# # #             torch_dtype=torch.float16,
# # #             quantization_config=quantization_config,
# # #             device_map="auto",
# # #         )
# # #         self.model.eval()
# # #         print("Model loaded.")

# # #     def answer_question(self, question, context_chunks):
# # #         question = normalize_dashes(question)
# # #         context_chunks = dedupe_chunks(context_chunks)
# # #         context_text = build_context(question, context_chunks)

# # #         user_prompt = (
# # #             "Context passages:\n"
# # #             f"{context_text}\n\n"
# # #             f"Question: {question}\n"
# # #             "Answer:"
# # #         )
# # #         messages = [
# # #             {"role": "system", "content": SYSTEM_PROMPT},
# # #             {"role": "user", "content": user_prompt},
# # #         ]
# # #         prompt = self.tokenizer.apply_chat_template(
# # #             messages,
# # #             tokenize=False,
# # #             add_generation_prompt=True,
# # #             enable_thinking=False,
# # #         )
# # #         inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
# # #         with self.torch.inference_mode():
# # #             output_ids = self.model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=96,
# # #                 do_sample=False,
# # #                 pad_token_id=self.tokenizer.eos_token_id,
# # #                 eos_token_id=self.tokenizer.eos_token_id,
# # #             )
# # #         answer_ids = output_ids[0][inputs.input_ids.shape[1]:]
# # #         raw_answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
# # #         return clean_generated_answer(raw_answer)


# # # def main():
# # #     parser = argparse.ArgumentParser()
# # #     parser.add_argument("--model", default=MODEL_NAME)
# # #     parser.add_argument("--input", default=str(DEFAULT_INPUT))
# # #     parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
# # #     parser.add_argument("--max_questions", type=int, default=None)
# # #     args = parser.parse_args()

# # #     with open(args.input, "r", encoding="utf-8") as f:
# # #         retrieval_results = json.load(f)
# # #     if args.max_questions is not None:
# # #         retrieval_results = retrieval_results[:args.max_questions]

# # #     print(f"Loaded {len(retrieval_results)} saved retrieval records from {args.input}")
# # #     reader = DocumentReader(args.model)
# # #     predictions = {}

# # #     for index, item in enumerate(retrieval_results, start=1):
# # #         question_id = str(item.get("id", index))
# # #         question = item.get("question", "")
# # #         chunks = item.get("retrieved_chunks", [])[:5]
# # #         answer = reader.answer_question(question, chunks)
# # #         predictions[question_id] = answer
# # #         if index % 10 == 0 or index == len(retrieval_results):
# # #             print(f"[{index}/{len(retrieval_results)}] {question[:65]} -> {answer}")

# # #     output_path = Path(args.output)
# # #     output_path.parent.mkdir(parents=True, exist_ok=True)
# # #     with open(output_path, "w", encoding="utf-8") as f:
# # #         json.dump(predictions, f, indent=2, ensure_ascii=False)
# # #     print(f"Saved {len(predictions)} predictions to {output_path}")


# # # if __name__ == "__main__":
# # #     main()


# # """Generate answers with Qwen3-8B using precomputed retrieval results.

# # This script deliberately does not run retrieval. It consumes the saved
# # retrieval results so the reader-model comparison uses exactly the same passages.

# # Reader-side changes in this version:
# #   * duplicate chunks (identical text) are dropped before prompting
# #   * questions that quote an artwork title get the exact-title record (if any
# #     retrieved chunk contains it) pulled out and shown first; if no chunk has an
# #     exact-title record, the model is told so, which stops near-title guesses
# #   * the prompt tells the model not to answer from a different date/entity
# #   * abstention-style answers are normalized to INSUFFICIENT EVIDENCE
# #   * the "1. 5" -> "1.5" regex was removed (it could corrupt dates/lists)

# # NOT handled here (must be done in the retrieval step, because retrieval is
# # precomputed): normalizing en/em dashes to "-" in the query (corpus uses
# # "2026-27"), and an exact-title index over the CMOA collection.
# # """

# # # import argparse
# # # import json
# # # import re
# # # from pathlib import Path

# # # PROJECT_DIR = Path(__file__).resolve().parent.parent
# # # DEFAULT_INPUT = PROJECT_DIR / "results" / "sparse_results.json"
# # # DEFAULT_OUTPUT = PROJECT_DIR / "system_outputs" / "system_output_qwen3_8b_sparse.json"
# # # MODEL_NAME = "Qwen/Qwen3-8B"
# # # ABSTAIN = "INSUFFICIENT EVIDENCE"

# # # _QUOTE_MAP = str.maketrans({
# # #     "\u201c": '"', "\u201d": '"', "\u201e": '"',
# # #     "\u2018": "'", "\u2019": "'",
# # #     "\u2013": "-", "\u2014": "-",
# # # })


# # # # ---------------------------------------------------------------- text helpers
# # # def norm(text):
# # #     """Casefold, straighten quotes/dashes, collapse whitespace."""
# # #     text = (text or "").translate(_QUOTE_MAP).casefold()
# # #     return re.sub(r"\s+", " ", text).strip()


# # # def normalize_dashes(text):
# # #     """En/em dash -> hyphen (the corpus writes seasons as 2026-27)."""
# # #     return (text or "").replace("\u2013", "-").replace("\u2014", "-")


# # # def dedupe_chunks(chunks):
# # #     seen, out = set(), []
# # #     for chunk in chunks:
# # #         key = norm(chunk.get("text", ""))
# # #         if key in seen:
# # #             continue
# # #         seen.add(key)
# # #         out.append(chunk)
# # #     return out


# # # def extract_quoted_title(question):
# # #     """Return the text between the first and last double quote, or None."""
# # #     q = question.translate(_QUOTE_MAP)
# # #     first, last = q.find('"'), q.rfind('"')
# # #     if first == -1 or last <= first:
# # #         return None
# # #     title = q[first + 1:last].strip()
# # #     return title or None


# # # def split_records(text):
# # #     """Split a collection chunk into individual records."""
# # #     parts = re.split(r"\n-{3}\n|\n\n(?=Title: )", text)
# # #     return [p.strip() for p in parts if p.strip()]


# # # def find_exact_title_records(title, chunks):
# # #     """Records whose 'Title:' line equals the quoted title (case/quote-insensitive)."""
# # #     target = norm(title)
# # #     found = []
# # #     for chunk in chunks:
# # #         for record in split_records(chunk.get("text", "")):
# # #             match = re.search(r"^Title:\s*(.+)$", record, flags=re.MULTILINE)
# # #             if match and norm(match.group(1)) == target:
# # #                 body = re.sub(r"^Page: .*\n?", "", record).strip()
# # #                 if body not in found:
# # #                     found.append(body)
# # #     return found


# # # # ------------------------------------------------------------- answer cleanup
# # # _ABSTAIN_STRICT_RE = re.compile(
# # #     r"^(?:insufficient evidence|no (?:information|mention|evidence)|not (?:provided|specified|stated|mentioned|available)|unknown|none)\.?$",
# # #     re.IGNORECASE,
# # # )


# # # def clean_generated_answer(text):
# # #     if not text:
# # #         return ""
# # #     text = text.strip()
# # #     text = re.sub(r"^\*+|\*+$", "", text).strip()
# # #     text = re.sub(r'^["\']+|["\']+$', "", text).strip()

# # #     # Strip conversational prefixes
# # #     prefixes = [
# # #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# # #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# # #         r"^the (?:correct )?answer is[:\s]*",
# # #         r"^direct (?:short )?answer[:\s]*",
# # #         r"^short answer[:\s]*",
# # #         r"^answer[:\s]*",
# # #         r"^sure[,!]??\s*",
# # #         r"^in the (?:provided )?context[,:]?\s*",
# # #         r"^from the (?:provided )?text[,:]?\s*",
# # #     ]
# # #     for pattern in prefixes:
# # #         text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

# # #     # Strip conversational sentence wrappers into concise extractive spans
# # #     wrappers = [
# # #         r"^.*?\b(?:was|is|are|were)\s+built by\s+(.+)$",
# # #         r"^.*?\blists?\s+.*?\s+as\s+(.+)$",
# # #         r"^.*?\bis the\s+(.+)$",
# # #         r"^(?:the\s+)?([A-Z][a-zA-Z\s]+?)\s+must\s+issue\b.*$",
# # #         r"^.*?\b(?:was|is)\s+completed in\s+(\d{4})\b.*$",
# # #         r"^.*?\boriginated from\s+(.+)$",
# # #         r"^.*?\brepresents?\s+(.+)$",
# # #         r"^.*?\bis\s+(\d+\s+stories(?:\s+tall)?).*$",
# # #         r"^.*?\boccurred on\s+([A-Z][a-z]+\s+\d{1,2},?\s+\d{4})\b.*$",
# # #     ]
# # #     for w in wrappers:
# # #         m = re.match(w, text, flags=re.IGNORECASE)
# # #         if m:
# # #             text = m.group(1).strip()
# # #             break

# # #     # Strip trailing period safely across any length (preserving accession numbers & initials)
# # #     if text.endswith(".") and not re.search(r"\b[A-Za-z]\.$", text) and not re.search(r"\d\.\d\.$", text):
# # #         text = text[:-1].strip()

# # #     # Only abstain if the answer is strictly an abstention phrase
# # #     if _ABSTAIN_STRICT_RE.match(text):
# # #         return ABSTAIN
# # #     if re.match(r"^(?:there is\s+)?insufficient evidence\b", text, re.I):
# # #         return ABSTAIN

# # #     return text


# # # # ------------------------------------------------------------------- prompting
# # # ENTITY_SENTENCE = (
# # #     "If a passage gives a fact about a different date, "
# # #     "team, building, or title than the one asked about, ignore it, even "
# # #     "if it appears first. "
# # # )


# # # def build_system_prompt(include_entity_sentence=True):
# # #     return (
# # #         "You are an exact, extractive question-answering system. "
# # #         "Extract the direct answer using only facts explicitly supported by the supplied context.\n"
# # #         "STRICT OUTPUT RULES:\n"
# # #         "1. Return ONLY the target answer entity, value, name, date, year, number, or short noun phrase.\n"
# # #         "2. Do NOT write full sentences. Do NOT repeat the question or provide conversational filler (e.g., never say 'The answer is...', 'Based on...', 'X represents...', or 'X was built by Y').\n"
# # #         "3. For questions asking 'how many', return only the number or quantity (e.g., '42' or '42 stories').\n"
# # #         "4. For questions asking for an artist, accession number, or location, return only the exact value (e.g., '62.19.2', 'Manuel Rivera').\n"
# # #         "5. For yes/no questions, begin directly with 'Yes' or 'No'.\n"
# # #         "6. Do not put a trailing period at the end of the answer.\n"
# # #         "7. Extract the best-supported candidate fact from the context. Output 'INSUFFICIENT EVIDENCE' ONLY if the passages contain absolutely no information about the entity asked."
# # #     )


# # # def build_context(question, chunks):
# # #     blocks = []
# # #     title = extract_quoted_title(question)
# # #     if title and "carnegie museum of art" in norm(question):
# # #         records = find_exact_title_records(title, chunks)
# # #         if records:
# # #             blocks.append(
# # #                 "[Exact-title record(s) for \"%s\" - answer from these only]\n%s"
# # #                 % (title, "\n\n".join(records))
# # #             )
# # #     for chunk in chunks:
# # #         blocks.append(
# # #             f"[Document: {chunk.get('title', 'Doc')}]\n{chunk.get('text', '')}"
# # #         )
# # #     return "\n\n".join(blocks)


# # # class DocumentReader:
# # #     def __init__(self, model_name, entity_sentence=True):
# # #         import torch
# # #         from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# # #         if not torch.cuda.is_available():
# # #             raise RuntimeError(
# # #                 "This Qwen3-8B test is configured for a CUDA GPU with 4-bit loading. "
# # #                 "In Colab, select Runtime > Change runtime type > T4 GPU, then rerun."
# # #             )

# # #         self.torch = torch
# # #         self.system_prompt = build_system_prompt(entity_sentence)
# # #         print(f"Loading {model_name} in 4-bit on {torch.cuda.get_device_name(0)}...")
# # #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)
# # #         quantization_config = BitsAndBytesConfig(
# # #             load_in_4bit=True,
# # #             bnb_4bit_quant_type="nf4",
# # #             bnb_4bit_compute_dtype=torch.float16,
# # #             bnb_4bit_use_double_quant=True,
# # #         )
# # #         self.model = AutoModelForCausalLM.from_pretrained(
# # #             model_name,
# # #             torch_dtype=torch.float16,
# # #             quantization_config=quantization_config,
# # #             device_map="auto",
# # #         )
# # #         self.model.eval()
# # #         print("Model loaded.")

# # #     def answer_question(self, question, context_chunks):
# # #         question = normalize_dashes(question)
# # #         context_chunks = dedupe_chunks(context_chunks)
# # #         context_text = build_context(question, context_chunks)

# # #         user_prompt = (
# # #             "Context passages:\n"
# # #             f"{context_text}\n\n"
# # #             f"Question: {question}\n"
# # #             "Direct Answer (minimal entity/value span only):"
# # #         )
# # #         messages = [
# # #             {"role": "system", "content": self.system_prompt},
# # #             {"role": "user", "content": user_prompt},
# # #         ]
# # #         prompt = self.tokenizer.apply_chat_template(
# # #             messages,
# # #             tokenize=False,
# # #             add_generation_prompt=True,
# # #             enable_thinking=False,
# # #         )
# # #         inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
# # #         with self.torch.inference_mode():
# # #             output_ids = self.model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=96,
# # #                 do_sample=False,
# # #                 pad_token_id=self.tokenizer.eos_token_id,
# # #                 eos_token_id=self.tokenizer.eos_token_id,
# # #             )
# # #         answer_ids = output_ids[0][inputs.input_ids.shape[1]:]
# # #         raw_answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
# # #         return clean_generated_answer(raw_answer)


# # # def main():
# # #     parser = argparse.ArgumentParser()
# # #     parser.add_argument("--model", default=MODEL_NAME)
# # #     parser.add_argument("--input", default=str(DEFAULT_INPUT))
# # #     parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
# # #     parser.add_argument("--max_questions", type=int, default=None)
# # #     parser.add_argument(
# # #         "--no_entity_sentence", action="store_true",
# # #         help="Drop the 'ignore facts about a different date/team/title' prompt sentence (for A/B testing).",
# # #     )
# # #     args = parser.parse_args()

# # #     with open(args.input, "r", encoding="utf-8") as f:
# # #         retrieval_results = json.load(f)
# # #     if args.max_questions is not None:
# # #         retrieval_results = retrieval_results[:args.max_questions]

# # #     print(f"Loaded {len(retrieval_results)} saved retrieval records from {args.input}")
# # #     reader = DocumentReader(args.model, entity_sentence=not args.no_entity_sentence)
# # #     predictions = {}

# # #     for index, item in enumerate(retrieval_results, start=1):
# # #         question_id = str(item.get("id", index))
# # #         question = item.get("question", "")
# # #         chunks = item.get("retrieved_chunks", [])[:5]
# # #         answer = reader.answer_question(question, chunks)
# # #         predictions[question_id] = answer
# # #         if index % 10 == 0 or index == len(retrieval_results):
# # #             print(f"[{index}/{len(retrieval_results)}] {question[:65]} -> {answer}")

# # #     output_path = Path(args.output)
# # #     output_path.parent.mkdir(parents=True, exist_ok=True)
# # #     with open(output_path, "w", encoding="utf-8") as f:
# # #         json.dump(predictions, f, indent=2, ensure_ascii=False)
# # #     print(f"Saved {len(predictions)} predictions to {output_path}")


# # # if __name__ == "__main__":
# # #     main()

# # import argparse
# # import json
# # import re
# # from pathlib import Path

# # PROJECT_DIR = Path(__file__).resolve().parent.parent
# # DEFAULT_INPUT = PROJECT_DIR / "results" / "sparse_results.json"
# # DEFAULT_OUTPUT = PROJECT_DIR / "system_outputs" / "system_output_qwen3_8b_sparse.json"
# # MODEL_NAME = "Qwen/Qwen3-8B"
# # ABSTAIN = "INSUFFICIENT EVIDENCE"

# # _QUOTE_MAP = str.maketrans({
# #     "\u201c": '"', "\u201d": '"', "\u201e": '"',
# #     "\u2018": "'", "\u2019": "'",
# #     "\u2013": "-", "\u2014": "-",
# # })


# # # ---------------------------------------------------------------- text helpers
# # def norm(text):
# #     """Casefold, straighten quotes/dashes, collapse whitespace."""
# #     text = (text or "").translate(_QUOTE_MAP).casefold()
# #     return re.sub(r"\s+", " ", text).strip()


# # def normalize_dashes(text):
# #     """En/em dash -> hyphen (the corpus writes seasons as 2026-27)."""
# #     return (text or "").replace("\u2013", "-").replace("\u2014", "-")


# # def dedupe_chunks(chunks):
# #     seen, out = set(), []
# #     for chunk in chunks:
# #         key = norm(chunk.get("text", ""))
# #         if key in seen:
# #             continue
# #         seen.add(key)
# #         out.append(chunk)
# #     return out


# # def extract_quoted_title(question):
# #     """Return the text between the first and last double quote, or None."""
# #     q = question.translate(_QUOTE_MAP)
# #     first, last = q.find('"'), q.rfind('"')
# #     if first == -1 or last <= first:
# #         return None
# #     title = q[first + 1:last].strip()
# #     return title or None


# # def split_records(text):
# #     """Split a collection chunk into individual records."""
# #     parts = re.split(r"\n-{3}\n|\n\n(?=Title: )", text)
# #     return [p.strip() for p in parts if p.strip()]


# # def find_exact_title_records(title, chunks):
# #     """Records whose 'Title:' line equals the quoted title (case/quote-insensitive)."""
# #     target = norm(title)
# #     found = []

# #     for chunk in chunks:
# #         for record in split_records(chunk.get("text", "")):
# #             match = re.search(
# #                 r"^Title:\s*(.+)$",
# #                 record,
# #                 flags=re.MULTILINE
# #             )

# #             if match and norm(match.group(1)) == target:
# #                 body = re.sub(r"^Page: .*\n?", "", record).strip()

# #                 if body not in found:
# #                     found.append(body)

# #     return found


# # # ------------------------------------------------------------- answer cleanup
# # _ABSTAIN_STRICT_RE = re.compile(
# #     r"^(?:insufficient evidence|no (?:information|mention|evidence)|"
# #     r"not (?:provided|specified|stated|mentioned|available)|unknown|none)\.?$",
# #     re.IGNORECASE,
# # )


# # def clean_generated_answer(text):
# #     """
# #     Clean formatting and conversational prefixes without unnecessarily
# #     shortening complete explanatory answers.
# #     """
# #     if not text:
# #         return ""

# #     text = text.strip()

# #     # Remove surrounding Markdown emphasis.
# #     text = re.sub(r"^\*+|\*+$", "", text).strip()

# #     # Remove surrounding quotation marks.
# #     text = re.sub(r'^["\']+|["\']+$', "", text).strip()

# #     # Normalize whitespace while preserving sentence structure.
# #     text = re.sub(r"\s+", " ", text).strip()

# #     # Strip conversational prefixes without changing the answer itself.
# #     prefixes = [
# #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# #         r"^the (?:correct )?answer is[:\s]*",
# #         r"^direct (?:short )?answer[:\s]*",
# #         r"^short answer[:\s]*",
# #         r"^answer[:\s]*",
# #         r"^sure[,!]?\s*",
# #         r"^in the (?:provided )?context[,:]?\s*",
# #         r"^from the (?:provided )?text[,:]?\s*",
# #     ]

# #     for pattern in prefixes:
# #         text = re.sub(
# #             pattern,
# #             "",
# #             text,
# #             flags=re.IGNORECASE
# #         ).strip()

# #     # Remove a trailing period only when it is sentence punctuation.
# #     # Preserve decimal values, initials, and accession numbers.
# #     if (
# #         text.endswith(".")
# #         and not re.search(r"\b[A-Za-z]\.$", text)
# #         and not re.search(r"\d\.\d\.$", text)
# #     ):
# #         text = text[:-1].strip()

# #     # Normalize explicit abstentions.
# #     if _ABSTAIN_STRICT_RE.match(text):
# #         return ABSTAIN

# #     if re.match(
# #         r"^(?:there is\s+)?insufficient evidence\b",
# #         text,
# #         re.IGNORECASE
# #     ):
# #         return ABSTAIN

# #     return text


# # # ------------------------------------------------------------------- prompting
# # ENTITY_SENTENCE = (
# #     "If a passage gives a fact about a different date, "
# #     "team, building, or title than the one asked about, ignore it, even "
# #     "if it appears first. "
# # )


# # def build_system_prompt(include_entity_sentence=True):
# #     """
# #     Construct the system prompt.

# #     Answers should be complete enough to address the question, but remain
# #     concise, evidence-grounded, and free of irrelevant details.
# #     """
# #     entity_instruction = ""

# #     if include_entity_sentence:
# #         entity_instruction = (
# #             "\n"
# #             "ENTITY DISAMBIGUATION:\n"
# #             "Identify the exact entity, attribute, relationship, date, team, "
# #             "building, event, or title requested by the question. "
# #             + ENTITY_SENTENCE
# #             + "Do not confuse similar people, teams, events, buildings, "
# #             "titles, dates, or identifiers. Prefer evidence that explicitly "
# #             "matches the entity asked about.\n"
# #         )

# #     return (
# #         "You are a precise, evidence-grounded question-answering system. "
# #         "Answer questions using only facts explicitly supported by the "
# #         "supplied context passages. Do not use outside knowledge, make "
# #         "assumptions, or invent details.\n\n"

# #         "ANSWERING RULES:\n"
# #         "1. Answer the question directly and completely. Provide enough "
# #         "detail to address what the question asks instead of reducing every "
# #         "answer to a single word, number, name, or short phrase.\n"

# #         "2. Use complete sentences when they make the answer clearer or "
# #         "more informative. A concise answer is appropriate for a simple "
# #         "factual question. Questions asking for explanations, descriptions, "
# #         "meanings, reasons, or multiple details should receive a complete "
# #         "explanation supported by the context.\n"

# #         "3. Include all relevant details needed to answer the question. "
# #         "Do not omit important information merely to keep the answer short, "
# #         "but do not add irrelevant background information.\n"

# #         "4. For questions asking 'how many', provide the quantity and its "
# #         "unit or relevant description when supported by the context.\n"

# #         "5. For questions asking for an artist, accession number, location, "
# #         "date, year, or other specific value, preserve the exact value "
# #         "stated in the context. Add a brief explanation when it helps "
# #         "answer the question.\n"

# #         "6. For questions asking what something represents, why something "
# #         "happened, how something works, or what something means, explain "
# #         "the relevant information rather than returning only an isolated "
# #         "name or phrase.\n"

# #         "7. For yes/no questions, begin with 'Yes' or 'No' when the context "
# #         "supports a definite answer. Include a brief explanation when "
# #         "relevant evidence is available.\n"

# #         "8. Preserve names, numbers, dates, identifiers, and other specific "
# #         "details as written in the context whenever possible. Do not change "
# #         "their meaning or precision.\n"

# #         "9. Do not repeat the question, use conversational filler, or begin "
# #         "with phrases such as 'The answer is...' or 'Based on the provided "
# #         "context...'. Start directly with the answer.\n"

# #         "10. Use only information supported by the supplied passages. "
# #         "Do not infer unsupported facts or fill gaps with outside knowledge.\n"

# #         "11. If the passages contain partial evidence, provide the relevant "
# #         "information that is supported and omit unsupported details. "
# #         "Do not abstain merely because some secondary detail is missing.\n"

# #         "12. Output 'INSUFFICIENT EVIDENCE' only when the supplied passages "
# #         "contain no relevant information that can answer the question.\n"

# #         "13. Return a readable answer with appropriate sentence structure "
# #         "and punctuation. Do not force every answer into a short noun phrase.\n"

# #         f"{entity_instruction}"
# #     )


# # def build_context(question, chunks):
# #     blocks = []

# #     title = extract_quoted_title(question)

# #     if title and "carnegie museum of art" in norm(question):
# #         records = find_exact_title_records(title, chunks)

# #         if records:
# #             blocks.append(
# #                 '[Exact-title record(s) for "%s" - '
# #                 "prioritize these records when answering]\n%s"
# #                 % (title, "\n\n".join(records))
# #             )

# #     for chunk in chunks:
# #         blocks.append(
# #             f"[Document: {chunk.get('title', 'Doc')}]\n"
# #             f"{chunk.get('text', '')}"
# #         )

# #     return "\n\n".join(blocks)


# # # --------------------------------------------------------------- model reader
# # class DocumentReader:
# #     def __init__(self, model_name, entity_sentence=True):
# #         import torch
# #         from transformers import (
# #             AutoModelForCausalLM,
# #             AutoTokenizer,
# #             BitsAndBytesConfig,
# #         )

# #         if not torch.cuda.is_available():
# #             raise RuntimeError(
# #                 "This Qwen3-8B test is configured for a CUDA GPU with "
# #                 "4-bit loading. In Colab, select Runtime > Change runtime "
# #                 "type > T4 GPU, then rerun."
# #             )

# #         self.torch = torch
# #         self.system_prompt = build_system_prompt(entity_sentence)

# #         print(
# #             f"Loading {model_name} in 4-bit on "
# #             f"{torch.cuda.get_device_name(0)}..."
# #         )

# #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# #         quantization_config = BitsAndBytesConfig(
# #             load_in_4bit=True,
# #             bnb_4bit_quant_type="nf4",
# #             bnb_4bit_compute_dtype=torch.float16,
# #             bnb_4bit_use_double_quant=True,
# #         )

# #         self.model = AutoModelForCausalLM.from_pretrained(
# #             model_name,
# #             torch_dtype=torch.float16,
# #             quantization_config=quantization_config,
# #             device_map="auto",
# #         )

# #         self.model.eval()
# #         print("Model loaded.")

# #     def answer_question(self, question, context_chunks):
# #         question = normalize_dashes(question)
# #         context_chunks = dedupe_chunks(context_chunks)

# #         context_text = build_context(question, context_chunks)

# #         user_prompt = (
# #             "Use the following retrieved passages to answer the question.\n\n"
# #             "Context passages:\n"
# #             f"{context_text}\n\n"
# #             f"Question: {question}\n\n"
# #             "Answer:"
# #         )

# #         messages = [
# #             {
# #                 "role": "system",
# #                 "content": self.system_prompt,
# #             },
# #             {
# #                 "role": "user",
# #                 "content": user_prompt,
# #             },
# #         ]

# #         prompt = self.tokenizer.apply_chat_template(
# #             messages,
# #             tokenize=False,
# #             add_generation_prompt=True,
# #             enable_thinking=False,
# #         )

# #         inputs = self.tokenizer(
# #             prompt,
# #             return_tensors="pt"
# #         ).to(self.model.device)

# #         with self.torch.inference_mode():
# #             output_ids = self.model.generate(
# #                 **inputs,
# #                 max_new_tokens=160,
# #                 do_sample=False,
# #                 pad_token_id=self.tokenizer.eos_token_id,
# #                 eos_token_id=self.tokenizer.eos_token_id,
# #             )

# #         answer_ids = output_ids[0][inputs.input_ids.shape[1]:]

# #         raw_answer = self.tokenizer.decode(
# #             answer_ids,
# #             skip_special_tokens=True
# #         )

# #         return clean_generated_answer(raw_answer)


# # # ---------------------------------------------------------------------- main
# # def main():
# #     parser = argparse.ArgumentParser()

# #     parser.add_argument(
# #         "--model",
# #         default=MODEL_NAME
# #     )

# #     parser.add_argument(
# #         "--input",
# #         default=str(DEFAULT_INPUT)
# #     )

# #     parser.add_argument(
# #         "--output",
# #         default=str(DEFAULT_OUTPUT)
# #     )

# #     parser.add_argument(
# #         "--max_questions",
# #         type=int,
# #         default=None
# #     )

# #     parser.add_argument(
# #         "--no_entity_sentence",
# #         action="store_true",
# #         help=(
# #             "Disable the entity-disambiguation instruction "
# #             "for A/B testing."
# #         ),
# #     )

# #     args = parser.parse_args()

# #     with open(args.input, "r", encoding="utf-8") as f:
# #         retrieval_results = json.load(f)

# #     if args.max_questions is not None:
# #         retrieval_results = retrieval_results[:args.max_questions]

# #     print(
# #         f"Loaded {len(retrieval_results)} saved retrieval records "
# #         f"from {args.input}"
# #     )

# #     reader = DocumentReader(
# #         args.model,
# #         entity_sentence=not args.no_entity_sentence
# #     )

# #     predictions = {}

# #     for index, item in enumerate(retrieval_results, start=1):
# #         question_id = str(item.get("id", index))
# #         question = item.get("question", "")
# #         chunks = item.get("retrieved_chunks", [])[:5]

# #         answer = reader.answer_question(question, chunks)
# #         predictions[question_id] = answer

# #         if index % 10 == 0 or index == len(retrieval_results):
# #             print(
# #                 f"[{index}/{len(retrieval_results)}] "
# #                 f"{question[:65]} -> {answer}"
# #             )

# #     output_path = Path(args.output)
# #     output_path.parent.mkdir(parents=True, exist_ok=True)

# #     with open(output_path, "w", encoding="utf-8") as f:
# #         json.dump(
# #             predictions,
# #             f,
# #             indent=2,
# #             ensure_ascii=False
# #         )

# #     print(
# #         f"Saved {len(predictions)} predictions to {output_path}"
# #     )


# # if __name__ == "__main__":
# #     main()

# # import argparse
# # import json
# # import re
# # from pathlib import Path

# # PROJECT_DIR = Path(__file__).resolve().parent.parent
# # DEFAULT_INPUT = PROJECT_DIR / "results" / "sparse_results.json"
# # DEFAULT_OUTPUT = PROJECT_DIR / "system_outputs" / "system_output_qwen3_8b_sparse.json"
# # MODEL_NAME = "Qwen/Qwen3-8B"
# # ABSTAIN = "INSUFFICIENT EVIDENCE"

# # _QUOTE_MAP = str.maketrans({
# #     "\u201c": '"', "\u201d": '"', "\u201e": '"',
# #     "\u2018": "'", "\u2019": "'",
# #     "\u2013": "-", "\u2014": "-",
# # })


# # # ---------------------------------------------------------------- text helpers
# # def norm(text):
# #     """Casefold, straighten quotes/dashes, collapse whitespace."""
# #     text = (text or "").translate(_QUOTE_MAP).casefold()
# #     return re.sub(r"\s+", " ", text).strip()


# # def normalize_dashes(text):
# #     """En/em dash -> hyphen (the corpus writes seasons as 2026-27)."""
# #     return (text or "").replace("\u2013", "-").replace("\u2014", "-")


# # def dedupe_chunks(chunks):
# #     seen, out = set(), []
# #     for chunk in chunks:
# #         key = norm(chunk.get("text", ""))
# #         if key in seen:
# #             continue
# #         seen.add(key)
# #         out.append(chunk)
# #     return out


# # def extract_quoted_title(question):
# #     """Return the text between the first and last double quote, or None."""
# #     q = question.translate(_QUOTE_MAP)
# #     first, last = q.find('"'), q.rfind('"')
# #     if first == -1 or last <= first:
# #         return None
# #     title = q[first + 1:last].strip()
# #     return title or None


# # def split_records(text):
# #     """Split a collection chunk into individual records."""
# #     parts = re.split(r"\n-{3}\n|\n\n(?=Title: )", text)
# #     return [p.strip() for p in parts if p.strip()]


# # def find_exact_title_records(title, chunks):
# #     """Records whose 'Title:' line equals the quoted title (case/quote-insensitive)."""
# #     target = norm(title)
# #     found = []

# #     for chunk in chunks:
# #         for record in split_records(chunk.get("text", "")):
# #             match = re.search(
# #                 r"^Title:\s*(.+)$",
# #                 record,
# #                 flags=re.MULTILINE
# #             )

# #             if match and norm(match.group(1)) == target:
# #                 body = re.sub(r"^Page: .*\n?", "", record).strip()

# #                 if body not in found:
# #                     found.append(body)

# #     return found


# # # ------------------------------------------------------------- answer cleanup
# # _ABSTAIN_STRICT_RE = re.compile(
# #     r"^(?:insufficient evidence|no (?:information|mention|evidence)|"
# #     r"not (?:provided|specified|stated|mentioned|available)|unknown|none)\.?$",
# #     re.IGNORECASE,
# # )


# # def clean_generated_answer(text):
# #     """
# #     Clean formatting and conversational prefixes without unnecessarily
# #     shortening complete explanatory answers.
# #     """
# #     if not text:
# #         return ""

# #     text = text.strip()

# #     # Remove surrounding Markdown emphasis.
# #     text = re.sub(r"^\*+|\*+$", "", text).strip()

# #     # Remove surrounding quotation marks.
# #     text = re.sub(r'^["\']+|["\']+$', "", text).strip()

# #     # Normalize whitespace while preserving sentence structure.
# #     text = re.sub(r"\s+", " ", text).strip()

# #     # Strip conversational prefixes without changing the answer itself.
# #     prefixes = [
# #         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
# #         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
# #         r"^the (?:correct )?answer is[:\s]*",
# #         r"^direct (?:short )?answer[:\s]*",
# #         r"^short answer[:\s]*",
# #         r"^answer[:\s]*",
# #         r"^sure[,!]?\s*",
# #         r"^in the (?:provided )?context[,:]?\s*",
# #         r"^from the (?:provided )?text[,:]?\s*",
# #     ]

# #     for pattern in prefixes:
# #         text = re.sub(
# #             pattern,
# #             "",
# #             text,
# #             flags=re.IGNORECASE
# #         ).strip()

# #     # Remove a trailing period only when it is sentence punctuation.
# #     # Preserve decimal values, initials, and accession numbers.
# #     if (
# #         text.endswith(".")
# #         and not re.search(r"\b[A-Za-z]\.$", text)
# #         and not re.search(r"\d\.\d\.$", text)
# #     ):
# #         text = text[:-1].strip()

# #     # Normalize explicit abstentions.
# #     if _ABSTAIN_STRICT_RE.match(text):
# #         return ABSTAIN

# #     if re.match(
# #         r"^(?:there is\s+)?insufficient evidence\b",
# #         text,
# #         re.IGNORECASE
# #     ):
# #         return ABSTAIN

# #     return text


# # # ------------------------------------------------------------------- prompting
# # ENTITY_SENTENCE = (
# #     "If a passage gives a fact about a different date, "
# #     "team, building, or title than the one asked about, ignore it, even "
# #     "if it appears first. "
# # )


# # def build_system_prompt(include_entity_sentence=True):
# #     entity_instruction = ""

# #     if include_entity_sentence:
# #         entity_instruction = ENTITY_SENTENCE

# #     return (
# #         "You are an exact, evidence-grounded question-answering system. "
# #         "Answer the question using only facts explicitly supported by the "
# #         "supplied context passages. Do not use outside knowledge or guess.\n"

# #         "STRICT OUTPUT RULES:\n"
# #         "1. Answer the question directly and completely. "
# #         "Use a concise answer for simple factual questions, but provide "
# #         "a complete explanation when the question asks for a description, "
# #         "meaning, reason, or multiple details.\n"

# #         "2. Use complete sentences when appropriate. Do not force every "
# #         "answer into a single word, number, name, or short noun phrase. "
# #         "Include the relevant supporting details needed to answer the "
# #         "question, without adding irrelevant information.\n"

# #         "3. Identify the exact entity, attribute, and relationship "
# #         "requested by the question. Do not confuse similar people, "
# #         "teams, events, dates, buildings, titles, or identifiers.\n"

# #         f"{entity_instruction}"

# #         "4. For questions asking 'how many', provide the number or "
# #         "quantity and its unit or description when supported by the context.\n"

# #         "5. For questions asking for an artist, accession number, date, "
# #         "year, location, or other specific value, preserve the exact value "
# #         "stated in the context. Add a brief explanation if the question "
# #         "requires it.\n"

# #         "6. For questions asking what something represents, why something "
# #         "happened, how something works, or what something means, explain "
# #         "the relevant information rather than returning only an isolated "
# #         "name or phrase.\n"

# #         "7. For yes/no questions, begin directly with 'Yes' or 'No' and "
# #         "include a brief explanation when supported by the context.\n"

# #         "8. Do not repeat the question or provide conversational filler "
# #         "(e.g., never say 'The answer is...' or 'Based on the context...').\n"

# #         "9. Preserve names, numbers, dates, and identifiers exactly as "
# #         "written in the context whenever possible. Do not change their "
# #         "meaning or precision.\n"

# #         "10. Extract the best-supported answer from the context. If the "
# #         "passages contain partial information, provide what is supported "
# #         "without inventing missing details. Output 'INSUFFICIENT EVIDENCE' "
# #         "only if the passages contain no relevant information that can "
# #         "answer the question.\n"

# #         "11. Return a readable answer with appropriate sentence structure "
# #         "and punctuation. Do not omit relevant information merely to "
# #         "keep the answer short."
# #     )


# # def build_context(question, chunks):
# #     blocks = []

# #     title = extract_quoted_title(question)

# #     if title and "carnegie museum of art" in norm(question):
# #         records = find_exact_title_records(title, chunks)

# #         if records:
# #             blocks.append(
# #                 '[Exact-title record(s) for "%s" - '
# #                 "prioritize these records when answering]\n%s"
# #                 % (title, "\n\n".join(records))
# #             )

# #     for chunk in chunks:
# #         blocks.append(
# #             f"[Document: {chunk.get('title', 'Doc')}]\n"
# #             f"{chunk.get('text', '')}"
# #         )

# #     return "\n\n".join(blocks)


# # # --------------------------------------------------------------- model reader
# # class DocumentReader:
# #     def __init__(self, model_name, entity_sentence=True):
# #         import torch
# #         from transformers import (
# #             AutoModelForCausalLM,
# #             AutoTokenizer,
# #             BitsAndBytesConfig,
# #         )

# #         if not torch.cuda.is_available():
# #             raise RuntimeError(
# #                 "This Qwen3-8B test is configured for a CUDA GPU with "
# #                 "4-bit loading. In Colab, select Runtime > Change runtime "
# #                 "type > T4 GPU, then rerun."
# #             )

# #         self.torch = torch
# #         self.system_prompt = build_system_prompt(entity_sentence)

# #         print(
# #             f"Loading {model_name} in 4-bit on "
# #             f"{torch.cuda.get_device_name(0)}..."
# #         )

# #         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

# #         quantization_config = BitsAndBytesConfig(
# #             load_in_4bit=True,
# #             bnb_4bit_quant_type="nf4",
# #             bnb_4bit_compute_dtype=torch.float16,
# #             bnb_4bit_use_double_quant=True,
# #         )

# #         self.model = AutoModelForCausalLM.from_pretrained(
# #             model_name,
# #             torch_dtype=torch.float16,
# #             quantization_config=quantization_config,
# #             device_map="auto",
# #         )

# #         self.model.eval()
# #         print("Model loaded.")

# #     def answer_question(self, question, context_chunks):
# #         question = normalize_dashes(question)
# #         context_chunks = dedupe_chunks(context_chunks)

# #         context_text = build_context(question, context_chunks)

# #         user_prompt = (
# #             "Use the following retrieved passages to answer the question.\n\n"
# #             "Context passages:\n"
# #             f"{context_text}\n\n"
# #             f"Question: {question}\n\n"
# #             "Answer:"
# #         )

# #         messages = [
# #             {
# #                 "role": "system",
# #                 "content": self.system_prompt,
# #             },
# #             {
# #                 "role": "user",
# #                 "content": user_prompt,
# #             },
# #         ]

# #         prompt = self.tokenizer.apply_chat_template(
# #             messages,
# #             tokenize=False,
# #             add_generation_prompt=True,
# #             enable_thinking=False,
# #         )

# #         inputs = self.tokenizer(
# #             prompt,
# #             return_tensors="pt"
# #         ).to(self.model.device)

# #         with self.torch.inference_mode():
# #             output_ids = self.model.generate(
# #                 **inputs,
# #                 max_new_tokens=160,
# #                 do_sample=False,
# #                 pad_token_id=self.tokenizer.eos_token_id,
# #                 eos_token_id=self.tokenizer.eos_token_id,
# #             )

# #         answer_ids = output_ids[0][inputs.input_ids.shape[1]:]

# #         raw_answer = self.tokenizer.decode(
# #             answer_ids,
# #             skip_special_tokens=True
# #         )

# #         return clean_generated_answer(raw_answer)


# # # ---------------------------------------------------------------------- main
# # def main():
# #     parser = argparse.ArgumentParser()

# #     parser.add_argument(
# #         "--model",
# #         default=MODEL_NAME
# #     )

# #     parser.add_argument(
# #         "--input",
# #         default=str(DEFAULT_INPUT)
# #     )

# #     parser.add_argument(
# #         "--output",
# #         default=str(DEFAULT_OUTPUT)
# #     )

# #     parser.add_argument(
# #         "--max_questions",
# #         type=int,
# #         default=None
# #     )

# #     parser.add_argument(
# #         "--no_entity_sentence",
# #         action="store_true",
# #         help=(
# #             "Disable the entity-disambiguation instruction "
# #             "for A/B testing."
# #         ),
# #     )

# #     args = parser.parse_args()

# #     with open(args.input, "r", encoding="utf-8") as f:
# #         retrieval_results = json.load(f)

# #     if args.max_questions is not None:
# #         retrieval_results = retrieval_results[:args.max_questions]

# #     print(
# #         f"Loaded {len(retrieval_results)} saved retrieval records "
# #         f"from {args.input}"
# #     )

# #     reader = DocumentReader(
# #         args.model,
# #         entity_sentence=not args.no_entity_sentence
# #     )

# #     predictions = {}

# #     for index, item in enumerate(retrieval_results, start=1):
# #         question_id = str(item.get("id", index))
# #         question = item.get("question", "")
# #         chunks = item.get("retrieved_chunks", [])[:5]

# #         answer = reader.answer_question(question, chunks)
# #         predictions[question_id] = answer

# #         if index % 10 == 0 or index == len(retrieval_results):
# #             print(
# #                 f"[{index}/{len(retrieval_results)}] "
# #                 f"{question[:65]} -> {answer}"
# #             )

# #     output_path = Path(args.output)
# #     output_path.parent.mkdir(parents=True, exist_ok=True)

# #     with open(output_path, "w", encoding="utf-8") as f:
# #         json.dump(
# #             predictions,
# #             f,
# #             indent=2,
# #             ensure_ascii=False
# #         )

# #     print(
# #         f"Saved {len(predictions)} predictions to {output_path}"
# #     )


# # if __name__ == "__main__":
# #     main()
# import argparse
# import json
# import re
# from pathlib import Path

# PROJECT_DIR = Path(__file__).resolve().parent.parent
# DEFAULT_INPUT = PROJECT_DIR / "results" / "sparse_results.json"
# DEFAULT_OUTPUT = PROJECT_DIR / "system_outputs" / "system_output_qwen3_8b_sparse.json"
# MODEL_NAME = "Qwen/Qwen3-8B"
# ABSTAIN = "INSUFFICIENT EVIDENCE"

# _QUOTE_MAP = str.maketrans({
#     "\u201c": '"', "\u201d": '"', "\u201e": '"',
#     "\u2018": "'", "\u2019": "'",
#     "\u2013": "-", "\u2014": "-",
# })


# # ---------------------------------------------------------------- text helpers
# def norm(text):
#     """Casefold, straighten quotes/dashes, collapse whitespace."""
#     text = (text or "").translate(_QUOTE_MAP).casefold()
#     return re.sub(r"\s+", " ", text).strip()


# def normalize_dashes(text):
#     """En/em dash -> hyphen (the corpus writes seasons as 2026-27)."""
#     return (text or "").replace("\u2013", "-").replace("\u2014", "-")


# def dedupe_chunks(chunks):
#     seen, out = set(), []
#     for chunk in chunks:
#         key = norm(chunk.get("text", ""))
#         if key in seen:
#             continue
#         seen.add(key)
#         out.append(chunk)
#     return out


# def extract_quoted_title(question):
#     """Return the text between the first and last double quote, or None."""
#     q = question.translate(_QUOTE_MAP)
#     first, last = q.find('"'), q.rfind('"')
#     if first == -1 or last <= first:
#         return None
#     title = q[first + 1:last].strip()
#     return title or None


# def split_records(text):
#     """Split a collection chunk into individual records."""
#     parts = re.split(r"\n-{3}\n|\n\n(?=Title: )", text)
#     return [p.strip() for p in parts if p.strip()]


# def find_exact_title_records(title, chunks):
#     """Records whose 'Title:' line equals the quoted title (case/quote-insensitive)."""
#     target = norm(title)
#     found = []

#     for chunk in chunks:
#         for record in split_records(chunk.get("text", "")):
#             match = re.search(
#                 r"^Title:\s*(.+)$",
#                 record,
#                 flags=re.MULTILINE
#             )

#             if match and norm(match.group(1)) == target:
#                 body = re.sub(r"^Page: .*\n?", "", record).strip()

#                 if body not in found:
#                     found.append(body)

#     return found


# # ------------------------------------------------------------- answer cleanup
# _ABSTAIN_STRICT_RE = re.compile(
#     r"^(?:insufficient evidence|no (?:information|mention|evidence)|"
#     r"not (?:provided|specified|stated|mentioned|available)|unknown|none)\.?$",
#     re.IGNORECASE,
# )


# def clean_generated_answer(text):
#     """
#     Clean formatting and conversational prefixes without unnecessarily
#     shortening complete explanatory answers.
#     """
#     if not text:
#         return ""

#     text = text.strip()

#     # Remove surrounding Markdown emphasis.
#     text = re.sub(r"^\*+|\*+$", "", text).strip()

#     # Remove surrounding quotation marks.
#     text = re.sub(r'^["\']+|["\']+$', "", text).strip()

#     # Normalize whitespace while preserving sentence structure.
#     text = re.sub(r"\s+", " ", text).strip()

#     # Strip conversational prefixes without changing the answer itself.
#     prefixes = [
#         r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
#         r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
#         r"^the (?:correct )?answer is[:\s]*",
#         r"^direct (?:short )?answer[:\s]*",
#         r"^short answer[:\s]*",
#         r"^answer[:\s]*",
#         r"^sure[,!]?\s*",
#         r"^in the (?:provided )?context[,:]?\s*",
#         r"^from the (?:provided )?text[,:]?\s*",
#     ]

#     for pattern in prefixes:
#         text = re.sub(
#             pattern,
#             "",
#             text,
#             flags=re.IGNORECASE
#         ).strip()

#     # Remove a trailing period only when it is sentence punctuation.
#     # Preserve decimal values, initials, and accession numbers.
#     if (
#         text.endswith(".")
#         and not re.search(r"\b[A-Za-z]\.$", text)
#         and not re.search(r"\d\.\d\.$", text)
#     ):
#         text = text[:-1].strip()

#     # Normalize explicit abstentions.
#     if _ABSTAIN_STRICT_RE.match(text):
#         return ABSTAIN

#     if re.match(
#         r"^(?:there is\s+)?insufficient evidence\b",
#         text,
#         re.IGNORECASE
#     ):
#         return ABSTAIN

#     return text


# # ------------------------------------------------------------------- prompting
# ENTITY_SENTENCE = (
#     "If a passage gives a fact about a different date, "
#     "team, building, or title than the one asked about, ignore it, even "
#     "if it appears first. "
# )


# def build_system_prompt(include_entity_sentence=True):
#     entity_instruction = ""

#     if include_entity_sentence:
#         entity_instruction = ENTITY_SENTENCE

#     return (
#         "You are a precise, evidence-grounded question-answering system. "
#         "Answer the question using only facts supported by the supplied "
#         "context passages. Do not use outside knowledge, make assumptions, "
#         "or guess.\n\n"

#         "Before answering, identify exactly what the question asks for, "
#         "including any required entities, attributes, dates, locations, "
#         "quantities, relationships, or explanations. Ensure the answer "
#         "includes every essential detail needed to answer correctly.\n\n"

#         "OUTPUT RULES:\n"
#         "1. Be concise but complete. Provide the shortest answer that fully "
#         "answers the question, typically one sentence. Use a second sentence "
#         "only when necessary to include essential information.\n"

#         "2. Answer the specific question. Do not provide a general description "
#         "when the question asks for a specific fact, and do not answer a "
#         "different or merely related question.\n"

#         "3. Preserve essential details. Include all requested names, dates, "
#         "numbers, locations, and relationships. If the question asks for "
#         "multiple items, provide all supported items. If it asks why or how, "
#         "give the key explanation rather than only a name or date.\n"

#         "4. Match the requested level of detail:\n"
#         "   - For a name, return the name.\n"
#         "   - For a number, year, date, or identifier, return the requested "
#         "value with any necessary units or context.\n"
#         "   - For who, what, when, or where questions, give the direct answer "
#         "and any detail needed to identify it unambiguously.\n"
#         "   - For how or why questions, provide a brief explanation with the "
#         "essential facts.\n"
#         "   - For lists or questions asking for several attributes, include "
#         "all relevant items supported by the context.\n"

#         "5. Avoid unnecessary verbosity. Do not repeat the question, add "
#         "introductory phrases, describe your reasoning or retrieval process, "
#         "or include unrelated background information. Do not add details "
#         "merely because they appear in the context.\n"

#         "6. Be precise with entities and relationships. Do not confuse "
#         "people, organizations, events, teams, dates, locations, or "
#         "identifiers with similar names. Preserve exact names, numbers, "
#         "and dates as written in the context whenever possible.\n"

#         f"{entity_instruction}"

#         "7. Use only supported information. Every factual claim must be "
#         "supported by the supplied context. Do not combine unrelated "
#         "passages to infer an answer unless their relationship is explicitly "
#         "supported.\n"

#         "8. Handle incomplete evidence carefully. If the context does not "
#         "contain enough information to answer the question reliably, respond "
#         "exactly: INSUFFICIENT EVIDENCE. Do not guess or explain why the "
#         "evidence is insufficient. If only part of a multi-part answer is "
#         "supported, provide the supported part only when it still answers "
#         "the question meaningfully; otherwise return INSUFFICIENT EVIDENCE.\n"

#         "9. Follow the question's scope. If it asks for one item, do not "
#         "provide an exhaustive list. If it asks for a complete date, do not "
#         "return only the year. If it asks for a specific event, distinguish "
#         "the event from its venue, performer, and date.\n"

#         "Before responding, silently check that the answer addresses the "
#         "exact question, includes every essential requested detail, contains "
#         "no unsupported facts, and is no longer than necessary.\n\n"

#         "Return only the answer. Do not include reasoning, confidence scores, "
#         "citations, or additional commentary unless explicitly requested."
#     )


# def build_context(question, chunks):
#     blocks = []

#     title = extract_quoted_title(question)

#     if title and "carnegie museum of art" in norm(question):
#         records = find_exact_title_records(title, chunks)

#         if records:
#             blocks.append(
#                 '[Exact-title record(s) for "%s" - '
#                 "prioritize these records when answering]\n%s"
#                 % (title, "\n\n".join(records))
#             )

#     for chunk in chunks:
#         blocks.append(
#             f"[Document: {chunk.get('title', 'Doc')}]\n"
#             f"{chunk.get('text', '')}"
#         )

#     return "\n\n".join(blocks)


# # --------------------------------------------------------------- model reader
# class DocumentReader:
#     def __init__(self, model_name, entity_sentence=True):
#         import torch
#         from transformers import (
#             AutoModelForCausalLM,
#             AutoTokenizer,
#             BitsAndBytesConfig,
#         )

#         if not torch.cuda.is_available():
#             raise RuntimeError(
#                 "This Qwen3-8B test is configured for a CUDA GPU with "
#                 "4-bit loading. In Colab, select Runtime > Change runtime "
#                 "type > T4 GPU, then rerun."
#             )

#         self.torch = torch
#         self.system_prompt = build_system_prompt(entity_sentence)

#         print(
#             f"Loading {model_name} in 4-bit on "
#             f"{torch.cuda.get_device_name(0)}..."
#         )

#         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

#         quantization_config = BitsAndBytesConfig(
#             load_in_4bit=True,
#             bnb_4bit_quant_type="nf4",
#             bnb_4bit_compute_dtype=torch.float16,
#             bnb_4bit_use_double_quant=True,
#         )

#         self.model = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             torch_dtype=torch.float16,
#             quantization_config=quantization_config,
#             device_map="auto",
#         )

#         self.model.eval()
#         print("Model loaded.")

#     def answer_question(self, question, context_chunks):
#         question = normalize_dashes(question)
#         context_chunks = dedupe_chunks(context_chunks)

#         context_text = build_context(question, context_chunks)

#         user_prompt = (
#             "Use the following retrieved passages to answer the question.\n\n"
#             "Context passages:\n"
#             f"{context_text}\n\n"
#             f"Question: {question}\n\n"
#             "Answer:"
#         )

#         messages = [
#             {
#                 "role": "system",
#                 "content": self.system_prompt,
#             },
#             {
#                 "role": "user",
#                 "content": user_prompt,
#             },
#         ]

#         prompt = self.tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True,
#             enable_thinking=False,
#         )

#         inputs = self.tokenizer(
#             prompt,
#             return_tensors="pt"
#         ).to(self.model.device)

#         with self.torch.inference_mode():
#             output_ids = self.model.generate(
#                 **inputs,
#                 max_new_tokens=160,
#                 do_sample=False,
#                 pad_token_id=self.tokenizer.eos_token_id,
#                 eos_token_id=self.tokenizer.eos_token_id,
#             )

#         answer_ids = output_ids[0][inputs.input_ids.shape[1]:]

#         raw_answer = self.tokenizer.decode(
#             answer_ids,
#             skip_special_tokens=True
#         )

#         return clean_generated_answer(raw_answer)


# # ---------------------------------------------------------------------- main
# def main():
#     parser = argparse.ArgumentParser()

#     parser.add_argument(
#         "--model",
#         default=MODEL_NAME
#     )

#     parser.add_argument(
#         "--input",
#         default=str(DEFAULT_INPUT)
#     )

#     parser.add_argument(
#         "--output",
#         default=str(DEFAULT_OUTPUT)
#     )

#     parser.add_argument(
#         "--max_questions",
#         type=int,
#         default=None
#     )

#     parser.add_argument(
#         "--no_entity_sentence",
#         action="store_true",
#         help=(
#             "Disable the entity-disambiguation instruction "
#             "for A/B testing."
#         ),
#     )

#     args = parser.parse_args()

#     with open(args.input, "r", encoding="utf-8") as f:
#         retrieval_results = json.load(f)

#     if args.max_questions is not None:
#         retrieval_results = retrieval_results[:args.max_questions]

#     print(
#         f"Loaded {len(retrieval_results)} saved retrieval records "
#         f"from {args.input}"
#     )

#     reader = DocumentReader(
#         args.model,
#         entity_sentence=not args.no_entity_sentence
#     )

#     predictions = {}

#     for index, item in enumerate(retrieval_results, start=1):
#         question_id = str(item.get("id", index))
#         question = item.get("question", "")
#         chunks = item.get("retrieved_chunks", [])[:5]

#         answer = reader.answer_question(question, chunks)
#         predictions[question_id] = answer

#         if index % 10 == 0 or index == len(retrieval_results):
#             print(
#                 f"[{index}/{len(retrieval_results)}] "
#                 f"{question[:65]} -> {answer}"
#             )

#     output_path = Path(args.output)
#     output_path.parent.mkdir(parents=True, exist_ok=True)

#     with open(output_path, "w", encoding="utf-8") as f:
#         json.dump(
#             predictions,
#             f,
#             indent=2,
#             ensure_ascii=False
#         )

#     print(
#         f"Saved {len(predictions)} predictions to {output_path}"
#     )


# if __name__ == "__main__":
#     main()




import argparse
import json
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_DIR / "results" / "sparse_results.json"
DEFAULT_OUTPUT = PROJECT_DIR / "system_outputs" / "system_output_qwen3_8b_sparse.json"
MODEL_NAME = "Qwen/Qwen3-8B"
ABSTAIN = "INSUFFICIENT EVIDENCE"

_QUOTE_MAP = str.maketrans({
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u2018": "'", "\u2019": "'",
    "\u2013": "-", "\u2014": "-",
})


# ---------------------------------------------------------------- text helpers
def norm(text):
    """Casefold, straighten quotes/dashes, collapse whitespace."""
    text = (text or "").translate(_QUOTE_MAP).casefold()
    return re.sub(r"\s+", " ", text).strip()


def normalize_dashes(text):
    """En/em dash -> hyphen (the corpus writes seasons as 2026-27)."""
    return (text or "").replace("\u2013", "-").replace("\u2014", "-")


def dedupe_chunks(chunks):
    seen, out = set(), []
    for chunk in chunks:
        key = norm(chunk.get("text", ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(chunk)
    return out


def extract_quoted_title(question):
    """Return the text between the first and last double quote, or None."""
    q = question.translate(_QUOTE_MAP)
    first, last = q.find('"'), q.rfind('"')
    if first == -1 or last <= first:
        return None
    title = q[first + 1:last].strip()
    return title or None


def split_records(text):
    """Split a collection chunk into individual records."""
    parts = re.split(r"\n-{3}\n|\n\n(?=Title: )", text)
    return [p.strip() for p in parts if p.strip()]


def find_exact_title_records(title, chunks):
    """Records whose 'Title:' line equals the quoted title (case/quote-insensitive)."""
    target = norm(title)
    found = []

    for chunk in chunks:
        for record in split_records(chunk.get("text", "")):
            match = re.search(
                r"^Title:\s*(.+)$",
                record,
                flags=re.MULTILINE
            )

            if match and norm(match.group(1)) == target:
                body = re.sub(r"^Page: .*\n?", "", record).strip()

                if body not in found:
                    found.append(body)

    return found


# ------------------------------------------------------------- answer cleanup
_ABSTAIN_STRICT_RE = re.compile(
    r"^(?:insufficient evidence|no (?:information|mention|evidence)|"
    r"not (?:provided|specified|stated|mentioned|available)|unknown|none)\.?$",
    re.IGNORECASE,
)


def clean_generated_answer(text):
    """
    Clean formatting and conversational prefixes without unnecessarily
    shortening complete explanatory answers.
    """
    if not text:
        return ""

    text = text.strip()

    # Remove surrounding Markdown emphasis.
    text = re.sub(r"^\*+|\*+$", "", text).strip()

    # Remove surrounding quotation marks.
    text = re.sub(r'^["\']+|["\']+$', "", text).strip()

    # Normalize whitespace while preserving sentence structure.
    text = re.sub(r"\s+", " ", text).strip()

    # Strip conversational prefixes without changing the answer itself.
    prefixes = [
        r"^based on the (?:provided )?(?:context|passage|information|text)[,:]?\s*",
        r"^according to the (?:provided )?(?:context|passage|information|text|catalog|article)[,:]?\s*",
        r"^the (?:correct )?answer is[:\s]*",
        r"^direct (?:short )?answer[:\s]*",
        r"^short answer[:\s]*",
        r"^answer[:\s]*",
        r"^sure[,!]?\s*",
        r"^in the (?:provided )?context[,:]?\s*",
        r"^from the (?:provided )?text[,:]?\s*",
    ]

    for pattern in prefixes:
        text = re.sub(
            pattern,
            "",
            text,
            flags=re.IGNORECASE
        ).strip()

    # Remove a trailing period only when it is sentence punctuation.
    # Preserve decimal values, initials, and accession numbers.
    if (
        text.endswith(".")
        and not re.search(r"\b[A-Za-z]\.$", text)
        and not re.search(r"\d\.\d\.$", text)
    ):
        text = text[:-1].strip()

    # Normalize explicit abstentions.
    if _ABSTAIN_STRICT_RE.match(text):
        return ABSTAIN

    if re.match(
        r"^(?:there is\s+)?insufficient evidence\b",
        text,
        re.IGNORECASE
    ):
        return ABSTAIN

    return text


# ------------------------------------------------------------------- prompting
ENTITY_SENTENCE = (
    "If a passage gives a fact about a different date, "
    "team, building, or title than the one asked about, ignore it, even "
    "if it appears first. "
)


def build_system_prompt(include_entity_sentence=True):
    entity_instruction = ""

    if include_entity_sentence:
        entity_instruction = ENTITY_SENTENCE

    return (
        "You are a precise, evidence-grounded question-answering system. "
        "Answer using only facts explicitly supported by the supplied context. "
        "Do not use outside knowledge, make assumptions, or guess.\n\n"

        "Give the shortest answer that directly and fully satisfies the question. "
        "Do not make an answer longer just to explain, justify, contextualize, "
        "or restate it. Do not remove essential information to make it shorter: "
        "include exactly what the question asks for, and nothing beyond that.\n\n"

        "RULES:\n"
        "1. Identify exactly what the question requests and provide only that "
        "information. Do not repeat the question or add an introduction, "
        "reasoning, commentary, or background details.\n"

        "2. If the question asks for a name, give the name. If it asks for a "
        "number, year, date, address, location, or identifier, give the exact "
        "requested value. Add units or a minimal label only when needed to make "
        "the answer clear.\n"

        "3. If the question asks for multiple specific items, include every "
        "requested item and no unrelated items. If it asks how or why, give "
        "only the brief explanation needed to answer that question.\n"

        "4. Do not add explanations or supporting details unless they are "
        "necessary to answer the question. Do not include facts merely because "
        "they appear in the context.\n"

        "5. Distinguish similar people, organizations, teams, events, dates, "
        "locations, titles, and identifiers. Preserve exact names and values "
        "from the context whenever possible.\n"

        f"{entity_instruction}"

        "6. Every factual claim must be supported by the supplied context. "
        "If the context does not contain enough information to answer reliably, "
        "respond exactly: INSUFFICIENT EVIDENCE. Do not guess or explain the "
        "absence of evidence.\n"

        "Before responding, silently check that you answered exactly what was "
        "asked, included all essential requested details, and added nothing "
        "unnecessary. Return only the answer."
    )


def build_context(question, chunks):
    blocks = []

    title = extract_quoted_title(question)

    if title and "carnegie museum of art" in norm(question):
        records = find_exact_title_records(title, chunks)

        if records:
            blocks.append(
                '[Exact-title record(s) for "%s" - '
                "prioritize these records when answering]\n%s"
                % (title, "\n\n".join(records))
            )

    for chunk in chunks:
        blocks.append(
            f"[Document: {chunk.get('title', 'Doc')}]\n"
            f"{chunk.get('text', '')}"
        )

    return "\n\n".join(blocks)


# --------------------------------------------------------------- model reader
class DocumentReader:
    def __init__(self, model_name, entity_sentence=True):
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "This Qwen3-8B test is configured for a CUDA GPU with "
                "4-bit loading. In Colab, select Runtime > Change runtime "
                "type > T4 GPU, then rerun."
            )

        self.torch = torch
        self.system_prompt = build_system_prompt(entity_sentence)

        print(
            f"Loading {model_name} in 4-bit on "
            f"{torch.cuda.get_device_name(0)}..."
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            quantization_config=quantization_config,
            device_map="auto",
        )

        self.model.eval()
        print("Model loaded.")

    def answer_question(self, question, context_chunks):
        question = normalize_dashes(question)
        context_chunks = dedupe_chunks(context_chunks)

        context_text = build_context(question, context_chunks)

        user_prompt = (
            "Use the following retrieved passages to answer the question.\n\n"
            "Context passages:\n"
            f"{context_text}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        messages = [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.model.device)

        with self.torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        answer_ids = output_ids[0][inputs.input_ids.shape[1]:]

        raw_answer = self.tokenizer.decode(
            answer_ids,
            skip_special_tokens=True
        )

        return clean_generated_answer(raw_answer)


# ---------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=MODEL_NAME
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT)
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT)
    )

    parser.add_argument(
        "--max_questions",
        type=int,
        default=None
    )

    parser.add_argument(
        "--no_entity_sentence",
        action="store_true",
        help=(
            "Disable the entity-disambiguation instruction "
            "for A/B testing."
        ),
    )

    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        retrieval_results = json.load(f)

    if args.max_questions is not None:
        retrieval_results = retrieval_results[:args.max_questions]

    print(
        f"Loaded {len(retrieval_results)} saved retrieval records "
        f"from {args.input}"
    )

    reader = DocumentReader(
        args.model,
        entity_sentence=not args.no_entity_sentence
    )

    predictions = {}

    for index, item in enumerate(retrieval_results, start=1):
        question_id = str(item.get("id", index))
        question = item.get("question", "")
        chunks = item.get("retrieved_chunks", [])[:5]

        answer = reader.answer_question(question, chunks)
        predictions[question_id] = answer

        if index % 10 == 0 or index == len(retrieval_results):
            print(
                f"[{index}/{len(retrieval_results)}] "
                f"{question[:65]} -> {answer}"
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            predictions,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"Saved {len(predictions)} predictions to {output_path}"
    )


if __name__ == "__main__":
    main()