"""Tests for sampling pipeline."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import random
from src.sampling import _sample_from, _exclude_ids, select_fewshot


def test_sample_from_deterministic():
    """Same seed produces same sample."""
    pool = [{"id": i} for i in range(100)]
    rng1 = random.Random(42)
    rng2 = random.Random(42)
    s1 = _sample_from(rng1, pool, 10)
    s2 = _sample_from(rng2, pool, 10)
    assert s1 == s2


def test_sample_from_correct_count():
    pool = [{"id": i} for i in range(100)]
    rng = random.Random(42)
    s = _sample_from(rng, pool, 20)
    assert len(s) == 20


def test_sample_from_no_duplicates():
    pool = [{"id": i} for i in range(100)]
    rng = random.Random(42)
    s = _sample_from(rng, pool, 50)
    ids = [item["id"] for item in s]
    assert len(ids) == len(set(ids))


def test_sample_from_too_many():
    pool = [{"id": i} for i in range(5)]
    rng = random.Random(42)
    try:
        _sample_from(rng, pool, 10)
        assert False, "Should raise ValueError"
    except ValueError:
        pass


def test_exclude_ids():
    pool = [{"id": i} for i in range(10)]
    excluded = {2, 5, 7}
    result = _exclude_ids(pool, excluded)
    assert len(result) == 7
    assert all(item["id"] not in excluded for item in result)


def test_exclude_ids_custom_key():
    pool = [{"question_id": i} for i in range(10)]
    excluded = {3, 6}
    result = _exclude_ids(pool, excluded, id_key="question_id")
    assert len(result) == 8


def test_fewshot_deterministic():
    """Few-shot selection is reproducible."""
    answers = {}
    for section in ["general/reskilling", "computer science", "allied health"]:
        section_answers = []
        for score in [1, 2, 3, 4]:
            for i in range(5):
                section_answers.append({
                    "id": f"{section}_{score}_{i}",
                    "question_id": f"q_{section}_{score}_{i}",
                    "section": section,
                    "text": f"Answer {i}",
                    "correctness": score,
                    "completeness": score,
                    "coherence": score,
                })
        answers[section] = section_answers

    items = {}
    for lang in ["python", "java", "javascript"]:
        items[lang] = [
            {"id": f"{lang}_{i}", "language": lang, "diff": "...", "issues": ["..."]}
            for i in range(10)
        ]

    r1 = select_fewshot(answers, items)
    r2 = select_fewshot(answers, items)

    assert len(r1["career_fewshot"]) == 12
    assert len(r1["software_fewshot"]) == 6
    # Deterministic
    assert [a["id"] for a in r1["career_fewshot"]] == [a["id"] for a in r2["career_fewshot"]]
    assert [a["id"] for a in r1["software_fewshot"]] == [a["id"] for a in r2["software_fewshot"]]


def test_fewshot_covers_all_sections_and_scores():
    """12 career fewshot = 1 per section x 4 score levels."""
    answers = {}
    for section in ["general/reskilling", "computer science", "allied health"]:
        section_answers = []
        for score in [1, 2, 3, 4]:
            for i in range(5):
                section_answers.append({
                    "id": f"{section}_{score}_{i}",
                    "question_id": f"q_{section}_{score}_{i}",
                    "section": section,
                    "text": f"Answer {i}",
                    "correctness": score,
                    "completeness": score,
                    "coherence": score,
                })
        answers[section] = section_answers

    items = {}
    for lang in ["python", "java", "javascript"]:
        items[lang] = [{"id": f"{lang}_{i}", "language": lang, "diff": "...", "issues": ["..."]} for i in range(10)]

    result = select_fewshot(answers, items)

    # Check coverage: each section x score level
    seen = set()
    for a in result["career_fewshot"]:
        seen.add((a["section"], a["correctness"]))
    expected = {(s, sc) for s in ["general/reskilling", "computer science", "allied health"] for sc in [1, 2, 3, 4]}
    assert seen == expected
