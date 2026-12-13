"""Load and filter HealthBench dataset."""

import json
from pathlib import Path

from config import RAW_DIR, HEALTHBENCH_EXCLUDED_THEMES


def load_healthbench(raw_dir: Path = RAW_DIR) -> dict:
    """Load HealthBench dataset.

    Returns dict with keys:
        conversations: list of dicts with id, theme, messages, rubric
        physician_grading: list of dicts for validation
    """
    path = raw_dir / "healthbench"
    conversations = _load_conversations(path)
    physician_grading = _load_physician_grading(path)
    return {
        "conversations": conversations,
        "physician_grading": physician_grading,
    }


def _load_conversations(path: Path) -> list:
    """Load and filter HealthBench conversations."""
    data_file = path / "healthbench.json"
    if not data_file.exists():
        return []

    with open(data_file, encoding="utf-8") as f:
        raw = json.load(f)

    conversations = []
    for record in raw:
        theme = record.get("theme", "")
        if theme in HEALTHBENCH_EXCLUDED_THEMES:
            continue
        if not _is_eligible(record):
            continue
        conversations.append({
            "id": record["id"],
            "theme": theme,
            "messages": record["messages"],
            "rubric": record["rubric"],
        })
    return conversations


def _is_eligible(record: dict) -> bool:
    """English, has rubric, ends with user turn."""
    if not record.get("rubric"):
        return False
    messages = record.get("messages", [])
    if not messages:
        return False
    if messages[-1].get("role") != "user":
        return False
    return True


def _load_physician_grading(path: Path) -> list:
    """Load physician grading data for validation."""
    grading_file = path / "physician_grading.json"
    if not grading_file.exists():
        return []
    with open(grading_file, encoding="utf-8") as f:
        return json.load(f)


def get_conversations_by_theme(conversations: list) -> dict[str, list]:
    """Group conversations by theme."""
    by_theme: dict[str, list] = {}
    for c in conversations:
        by_theme.setdefault(c["theme"], []).append(c)
    return by_theme


def get_themes(conversations: list) -> list[str]:
    """Get sorted list of unique themes."""
    return sorted({c["theme"] for c in conversations})
