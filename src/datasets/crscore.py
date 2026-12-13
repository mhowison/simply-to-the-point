"""Load and filter CRScore annotated subset."""

import json
from pathlib import Path

from config import RAW_DIR, CRSCORE_LANGUAGES


def load_crscore(raw_dir: Path = RAW_DIR) -> dict:
    """Load CRScore annotated subset.

    Returns dict with keys:
        items: list of dicts with id, language, diff, issues
    """
    path = raw_dir / "crscore"
    items = []

    for lang in CRSCORE_LANGUAGES:
        lang_file = path / f"{lang}.json"
        if not lang_file.exists():
            continue
        with open(lang_file, encoding="utf-8") as f:
            records = json.load(f)
        for record in records:
            if not _is_eligible(record):
                continue
            items.append({
                "id": record["id"],
                "language": lang,
                "diff": record["diff"],
                "issues": record["issues"],
            })
    return {"items": items}


def _is_eligible(record: dict) -> bool:
    """English, has human-curated issue list."""
    return bool(record.get("diff") and record.get("issues"))


def get_items_by_language(items: list) -> dict[str, list]:
    """Group items by programming language."""
    by_lang = {lang: [] for lang in CRSCORE_LANGUAGES}
    for item in items:
        by_lang[item["language"]].append(item)
    return by_lang
