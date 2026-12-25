from pathlib import Path

from grounded_rag.ingest import clean_text, load_directory, split_text

DOCS = Path(__file__).parent.parent / "data" / "docs"


def test_clean_text_removes_headers_and_extra_whitespace():
    raw = "IRR OF RA 10173 Page 2 of 29 \n Section 1.\t Title\xa0here  \n"
    assert clean_text(raw) == "Section 1. Title here"


def test_chunks_respect_the_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_neighbouring_chunks_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = split_text(text, size=200, overlap=40)
    last_words_of_first = chunks[0].split()[-3:]
    assert " ".join(last_words_of_first) in chunks[1]


def test_short_text_stays_in_one_chunk():
    assert split_text("A short sentence.") == ["A short sentence."]


def test_a_very_long_sentence_is_still_split():
    chunks = split_text("word " * 1000, size=200, overlap=40)
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_demo_documents_load_with_page_numbers():
    chunks = load_directory(DOCS)
    assert {c.source for c in chunks} == {
        "ra-10173-data-privacy-act.pdf",
        "ra-10173-irr.pdf",
    }
    assert len(chunks) > 100
    assert all(c.page >= 1 and c.text for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_breach_notification_rule_is_findable():
    chunks = load_directory(DOCS)
    assert any("seventy-two (72) hours" in c.text for c in chunks)
