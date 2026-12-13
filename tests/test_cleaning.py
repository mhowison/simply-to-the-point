"""Tests for Markdown cleaning module."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cleaning import clean_text


def test_strip_headers():
    text = "# Main Title\n## Subtitle\nContent here."
    result = clean_text(text, mode="readability")
    assert "# " not in result
    assert "Main Title." in result
    assert "Subtitle." in result
    assert "Content here." in result


def test_strip_emphasis():
    text = "This is **bold** and *italic* and ***both***."
    result = clean_text(text, mode="readability")
    assert "**" not in result
    assert "*" not in result or result.count("*") == 0
    assert "bold" in result
    assert "italic" in result


def test_strip_list_markers():
    text = "- Item one\n- Item two\n1. First\n2. Second"
    result = clean_text(text, mode="readability")
    assert "- " not in result
    assert "1. " not in result
    assert "Item one." in result
    assert "Second." in result


def test_remove_code_blocks_readability():
    text = "Before.\n```python\nprint('hello')\n```\nAfter."
    result = clean_text(text, mode="readability")
    assert "print" not in result
    assert "Before." in result
    assert "After." in result


def test_keep_code_blocks_length():
    text = "Before.\n```python\nprint('hello')\n```\nAfter."
    result = clean_text(text, mode="length")
    assert "print" in result
    assert "Before." in result
    assert "After." in result


def test_remove_inline_code_readability():
    text = "Use `pip install` to set up."
    result = clean_text(text, mode="readability")
    assert "`" not in result
    assert "set up." in result


def test_keep_inline_code_length():
    text = "Use `pip install` to set up."
    result = clean_text(text, mode="length")
    assert "pip install" in result


def test_strip_table():
    text = "| Header1 | Header2 |\n|---|---|\n| Cell1 | Cell2 |"
    result = clean_text(text, mode="readability")
    assert "|" not in result
    assert "Header1" in result
    assert "Cell1" in result
    # Separator row should be removed
    assert "---" not in result


def test_end_punctuation_added():
    text = "# Title\n- Item without period\nSentence with period."
    result = clean_text(text, mode="readability")
    assert "Title." in result
    assert "Item without period." in result
    assert "Sentence with period." in result


def test_no_double_period():
    text = "Already has period."
    result = clean_text(text, mode="readability")
    assert ".." not in result


def test_strip_links():
    text = "Click [here](https://example.com) for more."
    result = clean_text(text, mode="readability")
    assert "here" in result
    assert "https://" not in result
    assert "[" not in result


def test_strip_blockquotes():
    text = "> This is a quote.\n> Second line."
    result = clean_text(text, mode="readability")
    assert ">" not in result
    assert "This is a quote." in result


def test_determinism():
    """Cleaning must be deterministic."""
    text = "# Title\n- **Bold** item\n```code```\nEnd."
    r1 = clean_text(text, mode="readability")
    r2 = clean_text(text, mode="readability")
    assert r1 == r2


def test_invalid_mode():
    try:
        clean_text("test", mode="invalid")
        assert False, "Should raise ValueError"
    except ValueError:
        pass
