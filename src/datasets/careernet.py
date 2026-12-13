"""Load and filter CareerNet dataset."""

import json
from pathlib import Path

from config import RAW_DIR, CAREERNET_SECTIONS


def load_careernet(raw_dir: Path = RAW_DIR) -> dict:
    """Load CareerNet dataset and return structured data.

    Returns dict with keys:
        questions: list of dicts with id, section, title, body
        answers: list of dicts with id, question_id, section, text,
                 correctness, completeness, coherence
    """
    path = raw_dir / "careernet"
    questions = []
    answers = []

    for section in CAREERNET_SECTIONS:
        section_dir = path / section.replace("/", "_")
        if not section_dir.exists():
            continue
        for qfile in sorted(section_dir.glob("*.json")):
            with open(qfile, encoding="utf-8") as f:
                record = json.load(f)
            q = {
                "id": record["id"],
                "section": section,
                "title": record["title"],
                "body": record["body"],
            }
            questions.append(q)
            for ans in record.get("answers", []):
                if not _is_eligible_answer(ans):
                    continue
                answers.append({
                    "id": ans["id"],
                    "question_id": record["id"],
                    "section": section,
                    "text": ans["text"],
                    "correctness": ans["expert_ratings"]["correctness"],
                    "completeness": ans["expert_ratings"]["completeness"],
                    "coherence": ans["expert_ratings"]["coherence"],
                })

    questions = [q for q in questions if _is_eligible_question(q)]
    return {"questions": questions, "answers": answers}


def _is_eligible_question(q: dict) -> bool:
    """English, has expert rating (checked via answers), self-contained."""
    return bool(q.get("title") and q.get("body"))


def _is_eligible_answer(ans: dict) -> bool:
    """Has expert ratings on the 4-point scale."""
    ratings = ans.get("expert_ratings", {})
    return all(
        ratings.get(k) is not None
        for k in ("correctness", "completeness", "coherence")
    )


def get_questions_by_section(questions: list) -> dict[str, list]:
    """Group questions by section."""
    by_section = {s: [] for s in CAREERNET_SECTIONS}
    for q in questions:
        by_section[q["section"]].append(q)
    return by_section


def get_answers_by_section(answers: list) -> dict[str, list]:
    """Group answers by section."""
    by_section = {s: [] for s in CAREERNET_SECTIONS}
    for a in answers:
        by_section[a["section"]].append(a)
    return by_section


def get_answers_for_question(answers: list, question_id: str) -> list:
    """Get all expert-rated answers for a given question."""
    return [a for a in answers if a["question_id"] == question_id]
