"""Deterministic Markdown stripping with two modes.

Readability mode: for FK grade, CLI, sentence length, etc.
  1. Remove fenced code blocks (```...```)
  2. Remove inline code (`...`)
  3. Strip Markdown headers, emphasis, table pipes, list markers
  4. Append period to list items/headings lacking end punctuation

Length mode: for character count.
  Same as above but skip steps 1-2 (retain code blocks).
"""

import re


def clean_text(text: str, mode: str = "readability") -> str:
    """Clean Markdown text.

    Args:
        text: Raw Markdown text from LLM response.
        mode: "readability" or "length".
    """
    if mode not in ("readability", "length"):
        raise ValueError(f"Unknown mode: {mode}")

    result = text

    if mode == "readability":
        # Step 1: Remove fenced code blocks
        result = re.sub(r"```[\s\S]*?```", "", result)
        # Step 2: Remove inline code
        result = re.sub(r"`[^`\n]+`", "", result)

    # Step 3: Strip Markdown syntax
    result = _strip_markdown(result)

    # Step 4: Ensure end punctuation on list items and headings
    result = _ensure_end_punctuation(result)

    # Clean up excessive whitespace
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = result.strip()

    return result


def _strip_markdown(text: str) -> str:
    """Strip Markdown headers, emphasis, table pipes, list markers."""
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        # Strip headers (# ## ### etc.)
        line = re.sub(r"^#{1,6}\s+", "", line)

        # Strip bold/italic (*** ** * ___ __ _)
        line = re.sub(r"\*{3}(.+?)\*{3}", r"\1", line)
        line = re.sub(r"\*{2}(.+?)\*{2}", r"\1", line)
        line = re.sub(r"\*(.+?)\*", r"\1", line)
        line = re.sub(r"_{3}(.+?)_{3}", r"\1", line)
        line = re.sub(r"_{2}(.+?)_{2}", r"\1", line)
        line = re.sub(r"_(.+?)_", r"\1", line)

        # Strip strikethrough
        line = re.sub(r"~~(.+?)~~", r"\1", line)

        # Strip table pipes
        # Skip separator rows (e.g., |---|---|)
        if re.match(r"^\|[\s\-:|]+\|$", line.strip()):
            continue
        line = re.sub(r"\|", " ", line)

        # Strip unordered list markers (- * +)
        line = re.sub(r"^\s*[-*+]\s+", "", line)

        # Strip ordered list markers (1. 2. etc.)
        line = re.sub(r"^\s*\d+\.\s+", "", line)

        # Strip links [text](url) -> text
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)

        # Strip images ![alt](url) -> alt
        line = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", line)

        # Strip blockquote markers
        line = re.sub(r"^\s*>\s?", "", line)

        # Strip horizontal rules
        if re.match(r"^\s*[-*_]{3,}\s*$", line):
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def _ensure_end_punctuation(text: str) -> str:
    """Append period to lines that appear to be list items or headings
    but lack end punctuation, so they count as separate sentences."""
    lines = text.split("\n")
    result = []
    end_punct = set(".!?:;")
    for line in lines:
        stripped = line.rstrip()
        if stripped and stripped[-1] not in end_punct:
            # Only add period if line has content (not just whitespace)
            if stripped.strip():
                stripped = stripped + "."
        result.append(stripped)
    return "\n".join(result)
