import json
import re
import hashlib
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from io import BytesIO


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCES_FILE = PROJECT_DIR / "sources.json"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "documents.jsonl"

RAW_DIR = PROJECT_DIR / "data" / "raw"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

TIMEOUT = 30


# --------------------------------------------------
# Text cleaning
# --------------------------------------------------

def clean_text(text):
    """Normalize whitespace and remove unwanted characters."""

    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null bytes and control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

    # Normalize horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)

    return text.strip()


def clean_pdf_page_text(text):
    """Rejoin split words and wrapped lines from PDF extraction."""
    if not text:
        return ""

    # Rejoin hyphenated line breaks: e.g. "super-\nintendent" -> "superintendent"
    text = re.sub(r"(\b[\w]+)-\n([\w]+\b)", r"\1\2", text)

    # Within paragraphs, join lines that don't end with sentence-ending punctuation
    paragraphs = text.split("\n\n")
    cleaned_paragraphs = []

    for paragraph in paragraphs:
        lines = paragraph.split("\n")
        joined_lines = []
        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue
            if joined_lines:
                last_line = joined_lines[-1]
                # Join if the last line doesn't end with terminal punctuation
                if not re.search(r"[:.!?•–—]$", last_line):
                    joined_lines[-1] = f"{last_line} {line_str}"
                else:
                    joined_lines.append(line_str)
            else:
                joined_lines.append(line_str)

        if joined_lines:
            cleaned_paragraphs.append("\n".join(joined_lines))

    return "\n\n".join(cleaned_paragraphs)


# --------------------------------------------------
# HTML extraction
# --------------------------------------------------

def extract_html(content):
    """Extract readable text from an HTML response."""

    soup = BeautifulSoup(content, "html.parser")

    # Remove elements that usually contain boilerplate
    for element in soup([
        "script",
        "style",
        "noscript",
        "svg",
        "nav",
        "footer",
        "header",
        "form",
    ]):
        element.decompose()

    # Prefer the main content when available
    main = soup.find("main") or soup.find("article") or soup.body

    if main is None:
        main = soup

    text = main.get_text(separator="\n", strip=True)

    return clean_text(text)


# --------------------------------------------------
# PDF extraction
# --------------------------------------------------

def extract_pdf(content):
    """Extract text from a PDF byte stream."""

    reader = PdfReader(BytesIO(content))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            cleaned_page = clean_pdf_page_text(text)
            if cleaned_page:
                pages.append(
                    f"[Page {page_number}]\n{cleaned_page}"
                )

    return clean_text("\n\n".join(pages))


# --------------------------------------------------
# Local file handling
# --------------------------------------------------

def extract_local_file(path, file_type):
    """Read a local PDF, HTML, or text file."""

    if not path.exists():
        raise FileNotFoundError(f"Local file not found: {path}")

    if file_type == "pdf":
        return extract_pdf(path.read_bytes())

    if file_type == "html":
        return extract_html(path.read_bytes())

    # Plain text and other text formats
    content = path.read_text(encoding="utf-8", errors="replace")

    # Clean RTF tags if an RTF file was saved with .txt extension
    if content.startswith("{\\rtf"):
        content = re.sub(r"\\[a-zA-Z]+[0-9\-]* ?", " ", content)
        content = re.sub(r"[{}]", " ", content)

    return clean_text(content)


# --------------------------------------------------
# Source ingestion
# --------------------------------------------------

def ingest_source(source):
    """Download a source and extract its text, with local caching and fallback."""

    source_id = source["id"]
    url = source["url"]
    file_type = source["type"]

    parsed_url = urlparse(url)

    # Local file path
    if parsed_url.scheme == "" and not url.startswith("//"):
        local_path = Path(url)
        if not local_path.is_absolute():
            local_path = (PROJECT_DIR / url).resolve()

        if not local_path.is_relative_to(PROJECT_DIR.resolve()):
            raise ValueError("Local path is outside the project directory")

        text = extract_local_file(local_path, file_type)

    else:
        # Check if local fallback text or cached file exists first
        fallback_txt = RAW_DIR / "txt" / f"{source_id}.txt"
        fallback_html = RAW_DIR / "html" / f"{source_id}.html"
        fallback_pdf = RAW_DIR / "pdf" / f"{source_id}.pdf"

        if fallback_txt.exists() and fallback_txt.stat().st_size > 0:
            text = extract_local_file(fallback_txt, "txt")
        elif file_type == "html" and fallback_html.exists() and fallback_html.stat().st_size > 0:
            text = extract_html(fallback_html.read_bytes())
        elif file_type == "pdf" and fallback_pdf.exists() and fallback_pdf.stat().st_size > 0:
            text = extract_pdf(fallback_pdf.read_bytes())
        else:
            try:
                response = requests.get(
                    url,
                    headers=HEADERS,
                    timeout=TIMEOUT,
                )
                response.raise_for_status()

                content_type = response.headers.get("Content-Type", "").lower()

                if file_type == "html":
                    if "pdf" in content_type:
                        raise ValueError("Expected HTML but server returned PDF")
                    text = extract_html(response.content)
                    # Cache successful html
                    fallback_html.parent.mkdir(parents=True, exist_ok=True)
                    fallback_html.write_bytes(response.content)

                elif file_type == "pdf":
                    text = extract_pdf(response.content)
                    # Cache successful pdf
                    fallback_pdf.parent.mkdir(parents=True, exist_ok=True)
                    fallback_pdf.write_bytes(response.content)

                elif file_type == "txt":
                    text = clean_text(response.content.decode("utf-8", errors="replace"))

                else:
                    raise ValueError(f"Unsupported source type: {file_type}")

            except Exception as e:
                # If network fails but a local file exists, fall back to it
                if fallback_txt.exists():
                    text = extract_local_file(fallback_txt, "txt")
                else:
                    raise e

    if not text:
        raise ValueError("No text extracted from source")

    # Create a content fingerprint for future update detection
    content_hash = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    document = {
        "id": source_id,
        "title": source.get("title", source_id),
        "url": url,
        "category": source.get("category", "uncategorized"),
        "source_authority": source.get(
            "source_authority", "unknown"
        ),
        "type": file_type,
        "text": text,
        "content_hash": content_hash,
    }

    return document


# --------------------------------------------------
# Main pipeline
# --------------------------------------------------

def main():
    with open(SOURCES_FILE, "r", encoding="utf-8") as file:
        sources = json.load(file)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    successful = 0
    failed = []

    # "w" starts a fresh dataset on every run
    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:
        for index, source in enumerate(sources, start=1):
            source_id = source.get("id", f"source_{index}")

            try:
                document = ingest_source(source)

                output.write(
                    json.dumps(
                        document,
                        ensure_ascii=False
                    ) + "\n"
                )

                successful += 1

                print(
                    f"[{index}/{len(sources)}] "
                    f"SUCCESS: {source_id} "
                    f"({len(document['text'])} characters)"
                )

            except Exception as error:
                failed.append({
                    "id": source_id,
                    "url": source.get("url"),
                    "error": str(error),
                })

                print(
                    f"[{index}/{len(sources)}] "
                    f"FAILED: {source_id}: {error}"
                )

    # Save a report so failures can be retried
    report_path = (
        PROJECT_DIR / "data" / "processed" / "ingestion_errors.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            failed,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nIngestion complete.")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")
    print(f"Documents: {OUTPUT_FILE}")
    print(f"Error report: {report_path}")


if __name__ == "__main__":
    main()