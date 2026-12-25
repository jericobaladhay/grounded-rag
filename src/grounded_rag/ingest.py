"""Load PDFs and split them into page-tagged chunks for retrieval."""

import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# pypdf warns about harmless formatting quirks in some government PDFs
logging.getLogger("pypdf").setLevel(logging.ERROR)

CHUNK_SIZE = 1000  # characters
CHUNK_OVERLAP = 150  # characters shared between neighbouring chunks

# Running headers that repeat on every page and add no meaning
PAGE_HEADERS = re.compile(r"IRR OF RA 10173 Page \d+ of \d+", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.;:])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    text: str


def clean_text(text: str) -> str:
    """Remove running headers and collapse the whitespace that PDF extraction leaves."""
    text = PAGE_HEADERS.sub(" ", text)
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _split_long(sentence: str, size: int) -> list[str]:
    """Break a sentence longer than `size` at word boundaries."""
    pieces, current = [], ""
    for word in sentence.split(" "):
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def split_text(
    text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Pack whole sentences into chunks of at most `size` characters.

    Each chunk starts with the last `overlap` characters of the previous one,
    so a fact that falls on a boundary still appears whole in one chunk.
    """
    sentences: list[str] = []
    for sentence in SENTENCE_END.split(text):
        sentences.extend(_split_long(sentence, size - overlap))

    chunks, current = [], ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > size:
            chunks.append(current)
            tail = current[-overlap:]
            # Start the overlap at a word boundary, not in the middle of a word
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            current = f"{tail} {sentence}"
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def load_pdf(path: Path) -> list[Chunk]:
    """Extract each page of a PDF and split it into chunks tagged with the page number."""
    chunks = []
    for page_number, page in enumerate(PdfReader(path).pages, start=1):
        text = clean_text(page.extract_text() or "")
        for i, piece in enumerate(split_text(text)):
            chunks.append(
                Chunk(
                    id=f"{path.stem}-p{page_number}-c{i}",
                    source=path.name,
                    page=page_number,
                    text=piece,
                )
            )
    return chunks


def load_directory(directory: Path) -> list[Chunk]:
    """Load every PDF in a folder, in a stable order."""
    chunks = []
    for path in sorted(directory.glob("*.pdf")):
        chunks.extend(load_pdf(path))
    return chunks


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/docs")
    all_chunks = load_directory(folder)
    sources = sorted({c.source for c in all_chunks})
    print(f"Loaded {len(all_chunks)} chunks from {len(sources)} files")
    for source in sources:
        count = sum(1 for c in all_chunks if c.source == source)
        print(f"  {source}: {count} chunks")
    sample = all_chunks[len(all_chunks) // 2]
    print(f"\nSample chunk {sample.id} (page {sample.page}):\n{sample.text}")
