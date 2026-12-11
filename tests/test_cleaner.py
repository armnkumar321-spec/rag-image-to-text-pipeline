"""Unit tests for step 3. Run: python -m pytest -q"""

from rag_pipeline.cleaner import (
    clean_pages, clean_whitespace, is_page_number_line, normalize_text,
)
from rag_pipeline.models import Page


def test_normalize():
    assert normalize_text("“ﬁle” – ok​") == '"file" - ok'


def test_page_number_patterns():
    for s in ["12", "- 12 -", "Page 3", "Page 3 of 10", "3/10", "xii", "[4]"]:
        assert is_page_number_line(s), s
    for s in ["Chapter 12 begins", "2024 sales grew", "mix", "Round Robin"]:
        assert not is_page_number_line(s), s


def test_whitespace_reflow_and_hyphenation():
    raw = "manages hard-\nware   and\nprovides services .\n\n\n\nStates:\n\n- New\n\n- Ready"
    assert clean_whitespace(raw) == "manages hardware and provides services.\n\nStates:\n- New\n- Ready"


def _page(n, body):
    return Page("doc", "doc.pdf", n, f"My Course Notes - Unit 1\n\n{body}\n\nConfidential\nPage {n} of 3")


def test_header_footer_page_number_and_duplicates():
    # a real paragraph (3 lines) repeated at the bottom of two pages: must be kept once,
    # not mistaken for a footer
    repeated = "This paragraph is repeated\non two pages and is long\nenough to count as a duplicate."
    pages = [_page(1, "Alpha content here.\n\n" + repeated),
             _page(2, "Beta content here."),
             _page(3, "Gamma content here.\n\n" + repeated)]
    clean, report = clean_pages(pages)

    assert [p.page_number for p in clean] == [1, 2, 3]          # page numbers preserved
    assert clean[1].text == "Beta content here."
    flat = repeated.replace("\n", " ")
    assert flat in clean[0].text and flat not in clean[2].text
    assert report["duplicate_paragraphs_removed"] == 1
    for p in clean:
        assert "Confidential" not in p.text and "Unit 1" not in p.text and "Page" not in p.text
