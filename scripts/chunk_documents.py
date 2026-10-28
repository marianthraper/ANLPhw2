# # import json
# # import re
# # from pathlib import Path

# # from transformers import AutoTokenizer


# # # --------------------------------------------------
# # # Configuration
# # # --------------------------------------------------

# # PROJECT_DIR = Path(__file__).resolve().parent.parent

# # INPUT_FILE = PROJECT_DIR / "data" / "processed" / "documents.jsonl"
# # OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "chunks_1.jsonl"

# # TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # CHUNK_SIZE = 250
# # CHUNK_OVERLAP = 40

# # # CMOA entries are independent structured records separated by ---.
# # CMOA_DOCUMENT_ID = "cmoa_collection"
# # RECORD_SEPARATOR_RE = re.compile(r"(?m)^\s*---\s*$")
# # RECORD_SEPARATOR = "\n\n---\n\n"


# # # --------------------------------------------------
# # # Load tokenizer
# # # --------------------------------------------------

# # tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)


# # def count_tokens(text):
# #     """Count tokenizer tokens without decoding or modifying the text."""
# #     return len(
# #         tokenizer.encode(
# #             text,
# #             add_special_tokens=False,
# #             truncation=False,
# #             verbose=False,
# #         )
# #     )


# # def count_tokens_batch(texts, batch_size=512):
# #     """Count tokens in batches to avoid a huge intermediate allocation."""
# #     counts = []

# #     for start in range(0, len(texts), batch_size):
# #         batch = texts[start:start + batch_size]

# #         encoded = tokenizer(
# #             batch,
# #             add_special_tokens=False,
# #             truncation=False,
# #             verbose=False,
# #         )

# #         counts.extend(len(ids) for ids in encoded["input_ids"])

# #     return counts


# # def make_chunk(document, chunk_number, chunk_text):
# #     """Create a chunk while retaining the original document metadata."""
# #     title = document.get("title", document["id"])

# #     return {
# #         "chunk_id": f"{document['id']}_chunk_{chunk_number:04d}",
# #         "document_id": document["id"],
# #         "title": title,
# #         "url": document.get("url", ""),
# #         "category": document.get("category", "uncategorized"),
# #         "source_authority": document.get("source_authority", "unknown"),
# #         "text": chunk_text,
# #         "chunk_number": chunk_number,
# #         "token_count": count_tokens(chunk_text),
# #     }


# # def is_cmoa_collection(document):
# #     """Identify the Carnegie Museum artwork catalog document."""
# #     return (
# #         document.get("id") == CMOA_DOCUMENT_ID
# #         or Path(document.get("url", "")).name == "cmoa_formatted.txt"
# #     )


# # # --------------------------------------------------
# # # Record-aware chunking for Carnegie Museum of Art
# # # --------------------------------------------------

# # def chunk_cmoa_by_record(document):
# #     """
# #     Group complete CMOA artwork records into chunks.

# #     Records are separated by ---.
# #     Individual records are never split across chunks.
# #     Original field text, punctuation, and capitalization are preserved.
# #     """
# #     text = document.get("text", "")

# #     if not text.strip():
# #         return []

# #     title = document.get("title", document["id"])
# #     page_prefix = f"Page: {title}\n"

# #     # Split at the explicit record separators.
# #     # Strip surrounding whitespace without normalizing record contents.
# #     records = [
# #         record.strip()
# #         for record in RECORD_SEPARATOR_RE.split(text)
# #         if record.strip()
# #     ]

# #     if not records:
# #         return []

# #     # Count record tokens in batches.
# #     record_token_counts = count_tokens_batch(records)

# #     prefix_token_count = count_tokens(page_prefix)
# #     separator_token_count = count_tokens(RECORD_SEPARATOR)

# #     chunks = []
# #     group_records = []
# #     estimated_group_tokens = prefix_token_count

# #     def flush_group():
# #         nonlocal group_records, estimated_group_tokens

# #         if not group_records:
# #             return

# #         chunk_text = (
# #             page_prefix
# #             + RECORD_SEPARATOR.join(group_records)
# #         )

# #         chunks.append(
# #             make_chunk(
# #                 document,
# #                 len(chunks) + 1,
# #                 chunk_text,
# #             )
# #         )

# #         group_records = []
# #         estimated_group_tokens = prefix_token_count

# #     for record, record_tokens in zip(
# #         records,
# #         record_token_counts,
# #     ):
# #         # Account for the separator between adjacent records.
# #         extra_tokens = record_tokens

# #         if group_records:
# #             extra_tokens += separator_token_count

# #         # Start a new chunk if adding the record exceeds the target.
# #         if (
# #             group_records
# #             and estimated_group_tokens + extra_tokens > CHUNK_SIZE
# #         ):
# #             flush_group()
# #             extra_tokens = record_tokens

# #         # Keep oversized individual records intact.
# #         group_records.append(record)
# #         estimated_group_tokens += extra_tokens

# #     flush_group()

# #     return chunks


# # # --------------------------------------------------
# # # General document chunking
# # # --------------------------------------------------

# # def chunk_document(document):
# #     """
# #     Chunk CMOA by complete records and preserve text in other documents.
# #     """
# #     text = document.get("text", "").strip()

# #     if not text:
# #         return []

# #     title = document.get("title", document["id"])

# #     # Use record-aware chunking for the museum collection.
# #     if is_cmoa_collection(document):
# #         return chunk_cmoa_by_record(document)

# #     lines = [
# #         line.strip()
# #         for line in text.splitlines()
# #         if line.strip()
# #     ]

# #     # --------------------------------------------------
# #     # Markdown tables
# #     # --------------------------------------------------

# #     table_rows = [
# #         line
# #         for line in lines
# #         if line.count("|") >= 2
# #     ]

# #     has_markdown_table = (
# #         len(table_rows) >= 3
# #         and any(
# #             re.search(r"\|\s*:?-{3,}", row)
# #             for row in table_rows
# #         )
# #     )

# #     if has_markdown_table:
# #         chunks = []
# #         table_header = None
# #         row_number = 0

# #         for line in lines:
# #             if line.count("|") < 2:
# #                 continue

# #             # Skip Markdown separator rows.
# #             if re.fullmatch(r"[\s|:-]+", line):
# #                 continue

# #             if table_header is None:
# #                 table_header = line
# #                 continue

# #             row_text = (
# #                 f"Page: {title}\n"
# #                 f"Column headers: {table_header}\n"
# #                 f"Row: {line}"
# #             )

# #             row_number += 1

# #             chunks.append(
# #                 make_chunk(
# #                     document,
# #                     row_number,
# #                     row_text,
# #                 )
# #             )

# #         if chunks:
# #             return chunks

# #     # --------------------------------------------------
# #     # Structured rosters and schedules
# #     # --------------------------------------------------

# #     structured_title = bool(
# #         re.search(
# #             r"\b(roster|schedule|standings|depth chart|tax table)\b",
# #             title,
# #             re.IGNORECASE,
# #         )
# #     )

# #     if structured_title:
# #         section = title
# #         records = []

# #         for line in lines:
# #             if line.startswith("#"):
# #                 section = line.lstrip("#").strip()
# #                 continue

# #             if len(line) < 3:
# #                 continue

# #             records.append(
# #                 f"Page: {title}\n"
# #                 f"Section: {section}\n"
# #                 f"Record: {line}"
# #             )

# #         chunks = []
# #         group = []
# #         group_tokens = 0

# #         for record in records:
# #             record_tokens = count_tokens(record)

# #             if (
# #                 group
# #                 and group_tokens + record_tokens > CHUNK_SIZE
# #             ):
# #                 chunks.append(
# #                     make_chunk(
# #                         document,
# #                         len(chunks) + 1,
# #                         "\n".join(group),
# #                     )
# #                 )

# #                 group = []
# #                 group_tokens = 0

# #             group.append(record)
# #             group_tokens += record_tokens

# #         if group:
# #             chunks.append(
# #                 make_chunk(
# #                     document,
# #                     len(chunks) + 1,
# #                     "\n".join(group),
# #                 )
# #             )

# #         if chunks:
# #             return chunks

# #     # --------------------------------------------------
# #     # Ordinary prose: preserve original text using offsets
# #     # --------------------------------------------------

# #     encoded = tokenizer(
# #         text,
# #         add_special_tokens=False,
# #         return_offsets_mapping=True,
# #         truncation=False,
# #         verbose=False,
# #     )

# #     offsets = encoded["offset_mapping"]
# #     token_count = len(offsets)

# #     chunks = []
# #     start = 0

# #     while start < token_count:
# #         end = min(
# #             start + CHUNK_SIZE,
# #             token_count,
# #         )

# #         char_start = offsets[start][0]
# #         char_end = offsets[end - 1][1]

# #         # Slice the original text instead of decoding token IDs.
# #         chunk_text = text[char_start:char_end].strip()

# #         if chunk_text:
# #             chunks.append(
# #                 make_chunk(
# #                     document,
# #                     len(chunks) + 1,
# #                     f"Page: {title}\n{chunk_text}",
# #                 )
# #             )

# #         if end == token_count:
# #             break

# #         start = end - CHUNK_OVERLAP

# #     return chunks


# # # --------------------------------------------------
# # # Main pipeline
# # # --------------------------------------------------

# # def main():
# #     with open(
# #         INPUT_FILE,
# #         "r",
# #         encoding="utf-8",
# #     ) as file:
# #         documents = [
# #             json.loads(line)
# #             for line in file
# #             if line.strip()
# #         ]

# #     all_chunks = []
# #     cmoa_chunks = 0

# #     for document in documents:
# #         document_chunks = chunk_document(document)

# #         all_chunks.extend(document_chunks)

# #         if is_cmoa_collection(document):
# #             cmoa_chunks = len(document_chunks)

# #     OUTPUT_FILE.parent.mkdir(
# #         parents=True,
# #         exist_ok=True,
# #     )

# #     with open(
# #         OUTPUT_FILE,
# #         "w",
# #         encoding="utf-8",
# #     ) as file:
# #         for chunk in all_chunks:
# #             file.write(
# #                 json.dumps(
# #                     chunk,
# #                     ensure_ascii=False,
# #                 )
# #                 + "\n"
# #             )

# #     print("Documents processed:", len(documents))
# #     print("Total chunks created:", len(all_chunks))
# #     print("CMOA record-aware chunks:", cmoa_chunks)
# #     print("Chunks saved to:", OUTPUT_FILE)

# #     if all_chunks:
# #         token_counts = [
# #             chunk["token_count"]
# #             for chunk in all_chunks
# #         ]

# #         print("\nChunk statistics:")
# #         print("Minimum tokens:", min(token_counts))
# #         print("Maximum tokens:", max(token_counts))

# #         print(
# #             "Average tokens:",
# #             round(
# #                 sum(token_counts) / len(token_counts),
# #                 2,
# #             ),
# #         )

# #         oversized = sum(
# #             count > CHUNK_SIZE
# #             for count in token_counts
# #         )

# #         print(
# #             f"Chunks over {CHUNK_SIZE} tokens:",
# #             oversized,
# #         )


# # if __name__ == "__main__":
# #     main()

# import json
# import re
# from pathlib import Path

# from transformers import AutoTokenizer


# # --------------------------------------------------
# # Configuration
# # --------------------------------------------------

# PROJECT_DIR = Path(__file__).resolve().parent.parent

# INPUT_FILE = PROJECT_DIR / "data" / "processed" / "documents.jsonl"
# OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"

# TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# CHUNK_SIZE = 250
# CHUNK_OVERLAP = 40

# # Documents containing independent factual statements.
# FACT_BASED_DOCUMENT_IDS = {
#     "pitt_info_txt",
# }

# # CMOA entries are independent structured records separated by ---.
# CMOA_DOCUMENT_ID = "cmoa_collection"
# RECORD_SEPARATOR_RE = re.compile(r"(?m)^\s*---\s*$")
# RECORD_SEPARATOR = "\n\n---\n\n"


# # --------------------------------------------------
# # Load tokenizer
# # --------------------------------------------------

# tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)


# def count_tokens(text):
#     """Count tokenizer tokens without decoding or modifying the text."""
#     return len(
#         tokenizer.encode(
#             text,
#             add_special_tokens=False,
#             truncation=False,
#             verbose=False,
#         )
#     )


# def count_tokens_batch(texts, batch_size=512):
#     """Count tokens in batches to avoid a huge intermediate allocation."""
#     counts = []

#     for start in range(0, len(texts), batch_size):
#         batch = texts[start:start + batch_size]

#         encoded = tokenizer(
#             batch,
#             add_special_tokens=False,
#             truncation=False,
#             verbose=False,
#         )

#         counts.extend(len(ids) for ids in encoded["input_ids"])

#     return counts


# def make_chunk(document, chunk_number, chunk_text):
#     """Create a chunk while retaining the original document metadata."""
#     title = document.get("title", document["id"])

#     return {
#         "chunk_id": f"{document['id']}_chunk_{chunk_number:04d}",
#         "document_id": document["id"],
#         "title": title,
#         "url": document.get("url", ""),
#         "category": document.get("category", "uncategorized"),
#         "source_authority": document.get("source_authority", "unknown"),
#         "text": chunk_text,
#         "chunk_number": chunk_number,
#         "token_count": count_tokens(chunk_text),
#     }


# def is_cmoa_collection(document):
#     """Identify the Carnegie Museum artwork catalog document."""
#     return (
#         document.get("id") == CMOA_DOCUMENT_ID
#         or Path(document.get("url", "")).name == "cmoa_formatted.txt"
#     )


# # --------------------------------------------------
# # Fact-based chunking
# # --------------------------------------------------

# def chunk_facts_by_statement(document):
#     """
#     Create one chunk per independent factual statement.

#     Statements are separated by newlines.
#     Original statement text, punctuation, and capitalization are preserved.
#     Each chunk retains the original document metadata.
#     """
#     text = document.get("text", "")

#     if not text.strip():
#         return []

#     title = document.get("title", document["id"])

#     # Each nonempty line represents one independent factual statement.
#     statements = [
#         line.strip()
#         for line in text.splitlines()
#         if line.strip()
#     ]

#     chunks = []

#     for statement in statements:
#         chunk_number = len(chunks) + 1

#         chunk_text = (
#             f"Page: {title}\n"
#             f"{statement}"
#         )

#         chunks.append(
#             make_chunk(
#                 document,
#                 chunk_number,
#                 chunk_text,
#             )
#         )

#     return chunks


# # --------------------------------------------------
# # Record-aware chunking for Carnegie Museum of Art
# # --------------------------------------------------

# def chunk_cmoa_by_record(document):
#     """
#     Group complete CMOA artwork records into chunks.

#     Records are separated by ---.
#     Individual records are never split across chunks.
#     Original field text, punctuation, and capitalization are preserved.
#     """
#     text = document.get("text", "")

#     if not text.strip():
#         return []

#     title = document.get("title", document["id"])
#     page_prefix = f"Page: {title}\n"

#     # Split at the explicit record separators.
#     # Strip surrounding whitespace without normalizing record contents.
#     records = [
#         record.strip()
#         for record in RECORD_SEPARATOR_RE.split(text)
#         if record.strip()
#     ]

#     if not records:
#         return []

#     # Count record tokens in batches.
#     record_token_counts = count_tokens_batch(records)

#     prefix_token_count = count_tokens(page_prefix)
#     separator_token_count = count_tokens(RECORD_SEPARATOR)

#     chunks = []
#     group_records = []
#     estimated_group_tokens = prefix_token_count

#     def flush_group():
#         nonlocal group_records, estimated_group_tokens

#         if not group_records:
#             return

#         chunk_text = (
#             page_prefix
#             + RECORD_SEPARATOR.join(group_records)
#         )

#         chunks.append(
#             make_chunk(
#                 document,
#                 len(chunks) + 1,
#                 chunk_text,
#             )
#         )

#         group_records = []
#         estimated_group_tokens = prefix_token_count

#     for record, record_tokens in zip(
#         records,
#         record_token_counts,
#     ):
#         # Account for the separator between adjacent records.
#         extra_tokens = record_tokens

#         if group_records:
#             extra_tokens += separator_token_count

#         # Start a new chunk if adding the record exceeds the target.
#         if (
#             group_records
#             and estimated_group_tokens + extra_tokens > CHUNK_SIZE
#         ):
#             flush_group()
#             extra_tokens = record_tokens

#         # Keep oversized individual records intact.
#         group_records.append(record)
#         estimated_group_tokens += extra_tokens

#     flush_group()

#     return chunks


# # --------------------------------------------------
# # General document chunking
# # --------------------------------------------------

# def chunk_document(document):
#     """
#     Chunk CMOA by complete records and preserve text in other documents.
#     """
#     text = document.get("text", "").strip()

#     if not text:
#         return []

#     # --------------------------------------------------
#     # Independent factual statements
#     # --------------------------------------------------

#     if document.get("id") in FACT_BASED_DOCUMENT_IDS:
#         return chunk_facts_by_statement(document)

#     title = document.get("title", document["id"])

#     # Use record-aware chunking for the museum collection.
#     if is_cmoa_collection(document):
#         return chunk_cmoa_by_record(document)

#     lines = [
#         line.strip()
#         for line in text.splitlines()
#         if line.strip()
#     ]

#     # --------------------------------------------------
#     # Markdown tables
#     # --------------------------------------------------

#     table_rows = [
#         line
#         for line in lines
#         if line.count("|") >= 2
#     ]

#     has_markdown_table = (
#         len(table_rows) >= 3
#         and any(
#             re.search(r"\|\s*:?-{3,}", row)
#             for row in table_rows
#         )
#     )

#     if has_markdown_table:
#         chunks = []
#         table_header = None
#         row_number = 0

#         for line in lines:
#             if line.count("|") < 2:
#                 continue

#             # Skip Markdown separator rows.
#             if re.fullmatch(r"[\s|:-]+", line):
#                 continue

#             if table_header is None:
#                 table_header = line
#                 continue

#             row_text = (
#                 f"Page: {title}\n"
#                 f"Column headers: {table_header}\n"
#                 f"Row: {line}"
#             )

#             row_number += 1

#             chunks.append(
#                 make_chunk(
#                     document,
#                     row_number,
#                     row_text,
#                 )
#             )

#         if chunks:
#             return chunks

#     # --------------------------------------------------
#     # Structured rosters and schedules
#     # --------------------------------------------------

#     structured_title = bool(
#         re.search(
#             r"\b(roster|schedule|standings|depth chart|tax table)\b",
#             title,
#             re.IGNORECASE,
#         )
#     )

#     if structured_title:
#         section = title
#         records = []

#         for line in lines:
#             if line.startswith("#"):
#                 section = line.lstrip("#").strip()
#                 continue

#             if len(line) < 3:
#                 continue

#             records.append(
#                 f"Page: {title}\n"
#                 f"Section: {section}\n"
#                 f"Record: {line}"
#             )

#         chunks = []
#         group = []
#         group_tokens = 0

#         for record in records:
#             record_tokens = count_tokens(record)

#             if (
#                 group
#                 and group_tokens + record_tokens > CHUNK_SIZE
#             ):
#                 chunks.append(
#                     make_chunk(
#                         document,
#                         len(chunks) + 1,
#                         "\n".join(group),
#                     )
#                 )

#                 group = []
#                 group_tokens = 0

#             group.append(record)
#             group_tokens += record_tokens

#         if group:
#             chunks.append(
#                 make_chunk(
#                     document,
#                     len(chunks) + 1,
#                     "\n".join(group),
#                 )
#             )

#         if chunks:
#             return chunks

#     # --------------------------------------------------
#     # Ordinary prose: preserve original text using offsets
#     # --------------------------------------------------

#     encoded = tokenizer(
#         text,
#         add_special_tokens=False,
#         return_offsets_mapping=True,
#         truncation=False,
#         verbose=False,
#     )

#     offsets = encoded["offset_mapping"]
#     token_count = len(offsets)

#     chunks = []
#     start = 0

#     while start < token_count:
#         end = min(
#             start + CHUNK_SIZE,
#             token_count,
#         )

#         char_start = offsets[start][0]
#         char_end = offsets[end - 1][1]

#         # Slice the original text instead of decoding token IDs.
#         chunk_text = text[char_start:char_end].strip()

#         if chunk_text:
#             chunks.append(
#                 make_chunk(
#                     document,
#                     len(chunks) + 1,
#                     f"Page: {title}\n{chunk_text}",
#                 )
#             )

#         if end == token_count:
#             break

#         start = end - CHUNK_OVERLAP

#     return chunks


# # --------------------------------------------------
# # Main pipeline
# # --------------------------------------------------

# def main():
#     with open(
#         INPUT_FILE,
#         "r",
#         encoding="utf-8",
#     ) as file:
#         documents = [
#             json.loads(line)
#             for line in file
#             if line.strip()
#         ]

#     all_chunks = []
#     cmoa_chunks = 0
#     fact_based_chunks = 0

#     for document in documents:
#         document_chunks = chunk_document(document)

#         all_chunks.extend(document_chunks)

#         if is_cmoa_collection(document):
#             cmoa_chunks = len(document_chunks)

#         if document.get("id") in FACT_BASED_DOCUMENT_IDS:
#             fact_based_chunks = len(document_chunks)

#     OUTPUT_FILE.parent.mkdir(
#         parents=True,
#         exist_ok=True,
#     )

#     with open(
#         OUTPUT_FILE,
#         "w",
#         encoding="utf-8",
#     ) as file:
#         for chunk in all_chunks:
#             file.write(
#                 json.dumps(
#                     chunk,
#                     ensure_ascii=False,
#                 )
#                 + "\n"
#             )

#     print("Documents processed:", len(documents))
#     print("Total chunks created:", len(all_chunks))
#     print("CMOA record-aware chunks:", cmoa_chunks)
#     print("Pittsburgh fact-based chunks:", fact_based_chunks)
#     print("Chunks saved to:", OUTPUT_FILE)

#     if all_chunks:
#         token_counts = [
#             chunk["token_count"]
#             for chunk in all_chunks
#         ]

#         print("\nChunk statistics:")
#         print("Minimum tokens:", min(token_counts))
#         print("Maximum tokens:", max(token_counts))

#         print(
#             "Average tokens:",
#             round(
#                 sum(token_counts) / len(token_counts),
#                 2,
#             ),
#         )

#         oversized = sum(
#             count > CHUNK_SIZE
#             for count in token_counts
#         )

#         print(
#             f"Chunks over {CHUNK_SIZE} tokens:",
#             oversized,
#         )


# if __name__ == "__main__":
#     main()
import json
import re
from pathlib import Path

from transformers import AutoTokenizer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "data" / "processed" / "documents.jsonl"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"

TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 250
CHUNK_OVERLAP = 40

# Documents containing independent factual statements.
FACT_BASED_DOCUMENT_IDS = {
    "pitt_info_txt",
}

# CMOA entries are independent structured records separated by ---.
CMOA_DOCUMENT_ID = "cmoa_collection"
RECORD_SEPARATOR_RE = re.compile(r"(?m)^\s*---\s*$")
RECORD_SEPARATOR = "\n\n---\n\n"


# --------------------------------------------------
# Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def count_tokens(text):
    """Count tokenizer tokens without decoding or modifying the text."""
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )
    )


def count_tokens_batch(texts, batch_size=512):
    """Count tokens in batches to avoid a huge intermediate allocation."""
    counts = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        encoded = tokenizer(
            batch,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )

        counts.extend(len(ids) for ids in encoded["input_ids"])

    return counts


def make_chunk(document, chunk_number, chunk_text):
    """Create a chunk while retaining the original document metadata."""
    title = document.get("title", document["id"])

    return {
        "chunk_id": f"{document['id']}_chunk_{chunk_number:04d}",
        "document_id": document["id"],
        "title": title,
        "url": document.get("url", ""),
        "category": document.get("category", "uncategorized"),
        "source_authority": document.get("source_authority", "unknown"),
        "text": chunk_text,
        "chunk_number": chunk_number,
        "token_count": count_tokens(chunk_text),
    }


def is_cmoa_collection(document):
    """Identify the Carnegie Museum artwork catalog document."""
    return (
        document.get("id") == CMOA_DOCUMENT_ID
        or Path(document.get("url", "")).name == "cmoa_formatted.txt"
    )


# --------------------------------------------------
# Fact-based chunking
# --------------------------------------------------

def chunk_facts_by_statement(document):
    """
    Create one chunk per independent factual statement.

    Statements are separated by newlines.
    Original statement text, punctuation, and capitalization are preserved.
    Each chunk retains the original document metadata.
    """
    text = document.get("text", "")

    if not text.strip():
        return []

    title = document.get("title", document["id"])

    # Each nonempty line represents one independent factual statement.
    statements = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    chunks = []

    for statement in statements:
        chunk_number = len(chunks) + 1

        chunk_text = (
            f"Page: {title}\n"
            f"{statement}"
        )

        chunks.append(
            make_chunk(
                document,
                chunk_number,
                chunk_text,
            )
        )

    return chunks


# --------------------------------------------------
# Record-aware chunking for Carnegie Museum of Art
# --------------------------------------------------

def chunk_cmoa_by_record(document):
    """
    Group complete CMOA artwork records into chunks.

    Records are separated by ---.
    Individual records are never split across chunks.
    Original field text, punctuation, and capitalization are preserved.
    """
    text = document.get("text", "")

    if not text.strip():
        return []

    title = document.get("title", document["id"])
    page_prefix = f"Page: {title}\n"

    # Split at the explicit record separators.
    # Strip surrounding whitespace without normalizing record contents.
    records = [
        record.strip()
        for record in RECORD_SEPARATOR_RE.split(text)
        if record.strip()
    ]

    if not records:
        return []

    # Count record tokens in batches.
    record_token_counts = count_tokens_batch(records)

    prefix_token_count = count_tokens(page_prefix)
    separator_token_count = count_tokens(RECORD_SEPARATOR)

    chunks = []
    group_records = []
    estimated_group_tokens = prefix_token_count

    def flush_group():
        nonlocal group_records, estimated_group_tokens

        if not group_records:
            return

        chunk_text = (
            page_prefix
            + RECORD_SEPARATOR.join(group_records)
        )

        chunks.append(
            make_chunk(
                document,
                len(chunks) + 1,
                chunk_text,
            )
        )

        group_records = []
        estimated_group_tokens = prefix_token_count

    for record, record_tokens in zip(
        records,
        record_token_counts,
    ):
        # Account for the separator between adjacent records.
        extra_tokens = record_tokens

        if group_records:
            extra_tokens += separator_token_count

        # Start a new chunk if adding the record exceeds the target.
        if (
            group_records
            and estimated_group_tokens + extra_tokens > CHUNK_SIZE
        ):
            flush_group()
            extra_tokens = record_tokens

        # Keep oversized individual records intact.
        group_records.append(record)
        estimated_group_tokens += extra_tokens

    flush_group()

    return chunks


# --------------------------------------------------
# General document chunking
# --------------------------------------------------

def chunk_document(document):
    """
    Chunk CMOA by complete records and preserve text in other documents.
    """
    text = document.get("text", "").strip()

    if not text:
        return []

    # --------------------------------------------------
    # Independent factual statements
    # --------------------------------------------------

    if document.get("id") in FACT_BASED_DOCUMENT_IDS:
        return chunk_facts_by_statement(document)

    title = document.get("title", document["id"])

    # Use record-aware chunking for the museum collection.
    if is_cmoa_collection(document):
        return chunk_cmoa_by_record(document)

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    # --------------------------------------------------
    # Markdown tables
    # --------------------------------------------------

    table_rows = [
        line
        for line in lines
        if line.count("|") >= 2
    ]

    has_markdown_table = (
        len(table_rows) >= 3
        and any(
            re.search(r"\|\s*:?-{3,}", row)
            for row in table_rows
        )
    )

    if has_markdown_table:
        chunks = []
        table_header = None
        row_number = 0

        for line in lines:
            if line.count("|") < 2:
                continue

            # Skip Markdown separator rows.
            if re.fullmatch(r"[\s|:-]+", line):
                continue

            if table_header is None:
                table_header = line
                continue

            row_text = (
                f"Page: {title}\n"
                f"Column headers: {table_header}\n"
                f"Row: {line}"
            )

            row_number += 1

            chunks.append(
                make_chunk(
                    document,
                    row_number,
                    row_text,
                )
            )

        if chunks:
            return chunks

    # --------------------------------------------------
    # Structured rosters and schedules
    # --------------------------------------------------

    structured_title = bool(
        re.search(
            r"\b(roster|schedule|standings|depth chart|tax table)\b",
            title,
            re.IGNORECASE,
        )
    )

    if structured_title:
        section = title
        records = []

        for line in lines:
            if line.startswith("#"):
                section = line.lstrip("#").strip()
                continue

            if len(line) < 3:
                continue

            records.append(
                f"Page: {title}\n"
                f"Section: {section}\n"
                f"Record: {line}"
            )

        chunks = []
        group = []
        group_tokens = 0

        for record in records:
            record_tokens = count_tokens(record)

            if (
                group
                and group_tokens + record_tokens > CHUNK_SIZE
            ):
                chunks.append(
                    make_chunk(
                        document,
                        len(chunks) + 1,
                        "\n".join(group),
                    )
                )

                group = []
                group_tokens = 0

            group.append(record)
            group_tokens += record_tokens

        if group:
            chunks.append(
                make_chunk(
                    document,
                    len(chunks) + 1,
                    "\n".join(group),
                )
            )

        if chunks:
            return chunks

    # --------------------------------------------------
    # Ordinary prose: preserve original text using offsets
    # --------------------------------------------------

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )

    offsets = encoded["offset_mapping"]
    token_count = len(offsets)

    chunks = []
    start = 0

    while start < token_count:
        end = min(
            start + CHUNK_SIZE,
            token_count,
        )

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        # Slice the original text instead of decoding token IDs.
        chunk_text = text[char_start:char_end].strip()

        if chunk_text:
            chunks.append(
                make_chunk(
                    document,
                    len(chunks) + 1,
                    f"Page: {title}\n{chunk_text}",
                )
            )

        if end == token_count:
            break

        start = end - CHUNK_OVERLAP

    return chunks


# --------------------------------------------------
# Duplicate chunk removal
# --------------------------------------------------

def normalize_chunk_for_deduplication(chunk_text):
    """
    Normalize chunk text for exact-content duplicate detection.

    The leading Page: ... line is metadata rather than content, so it is
    ignored. Case and whitespace differences are normalized, but words,
    numbers, punctuation, and the remaining structural context are retained.
    """
    lines = chunk_text.splitlines()

    if lines and re.match(r"^\s*Page:\s*", lines[0], re.IGNORECASE):
        lines = lines[1:]

    return " ".join(" ".join(lines).casefold().split())


def deduplicate_chunks(chunks):
    """
    Remove chunks with duplicate normalized text, keeping the first copy.

    After removing duplicates, chunk numbers and IDs are regenerated within
    each document so the output has contiguous, unique chunk identifiers.
    """
    unique_chunks = []
    seen_content = set()
    duplicates_removed = 0

    for chunk in chunks:
        normalized_text = normalize_chunk_for_deduplication(
            chunk.get("text", "")
        )

        # Empty chunks should not normally be generated, but do not let an
        # empty normalized string cause unrelated empty chunks to survive.
        if not normalized_text or normalized_text in seen_content:
            duplicates_removed += 1
            continue

        seen_content.add(normalized_text)
        unique_chunks.append(chunk)

    # Rebuild IDs and chunk numbers after filtering, separately per document.
    next_number_by_document = {}

    for chunk in unique_chunks:
        document_id = chunk["document_id"]
        chunk_number = next_number_by_document.get(document_id, 0) + 1
        next_number_by_document[document_id] = chunk_number
        chunk["chunk_number"] = chunk_number
        chunk["chunk_id"] = f"{document_id}_chunk_{chunk_number:04d}"

    return unique_chunks, duplicates_removed


# --------------------------------------------------
# Main pipeline
# --------------------------------------------------

def main():
    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        documents = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    all_chunks = []

    for document in documents:
        document_chunks = chunk_document(document)
        all_chunks.extend(document_chunks)

    chunks_before_deduplication = len(all_chunks)
    all_chunks, duplicates_removed = deduplicate_chunks(all_chunks)

    cmoa_chunks = sum(
        chunk["document_id"] == CMOA_DOCUMENT_ID
        for chunk in all_chunks
    )
    fact_based_chunks = sum(
        chunk["document_id"] in FACT_BASED_DOCUMENT_IDS
        for chunk in all_chunks
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        for chunk in all_chunks:
            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                )
                + "\n"
            )

    print("Documents processed:", len(documents))
    print("Chunks before duplicate removal:", chunks_before_deduplication)
    print("Duplicate chunks removed:", duplicates_removed)
    print("Total unique chunks saved:", len(all_chunks))
    print("CMOA record-aware chunks:", cmoa_chunks)
    print("Pittsburgh fact-based chunks:", fact_based_chunks)
    print("Chunks saved to:", OUTPUT_FILE)

    if all_chunks:
        token_counts = [
            chunk["token_count"]
            for chunk in all_chunks
        ]

        print("\nChunk statistics:")
        print("Minimum tokens:", min(token_counts))
        print("Maximum tokens:", max(token_counts))

        print(
            "Average tokens:",
            round(
                sum(token_counts) / len(token_counts),
                2,
            ),
        )

        oversized = sum(
            count > CHUNK_SIZE
            for count in token_counts
        )

        print(
            f"Chunks over {CHUNK_SIZE} tokens:",
            oversized,
        )


if __name__ == "__main__":
    main()