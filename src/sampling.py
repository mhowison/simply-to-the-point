"""Sampling pipeline using seeds 1-4 with mutual exclusion."""

import random

from config import (
    SEED_FEWSHOT, SEED_SAMPLING, SEED_DRYRUN, SEED_VALIDATION,
    CAREERNET_PER_SECTION, HEALTHBENCH_PER_THEME, CRSCORE_PER_LANGUAGE,
    DRYRUN_PER_DOMAIN, CAREER_VALIDATION_PER_SECTION,
    HEALTH_VALIDATION_TRIPLES, STYLE_TEST_PER_SECTION,
    CAREERNET_SECTIONS, CRSCORE_LANGUAGES,
)


def _sample_from(rng: random.Random, pool: list, n: int) -> list:
    """Sample n items from pool without replacement."""
    if n > len(pool):
        raise ValueError(f"Cannot sample {n} from pool of {len(pool)}")
    return rng.sample(pool, n)


def _exclude_ids(pool: list, excluded_ids: set, id_key: str = "id") -> list:
    """Return pool items whose id is not in excluded_ids."""
    return [item for item in pool if item[id_key] not in excluded_ids]


def select_fewshot(
    career_answers_by_section: dict[str, list],
    crscore_items_by_language: dict[str, list],
) -> dict:
    """Seed 1: Select few-shot examples for judges.

    Career judge: 12 examples — 1 per section x 4 score levels.
    Software judge: 6 examples — 2 per language.
    Health grader: none.
    """
    rng = random.Random(SEED_FEWSHOT)

    career_fewshot = []
    for section in CAREERNET_SECTIONS:
        answers = career_answers_by_section[section]
        for score_level in [1, 2, 3, 4]:
            candidates = [a for a in answers if a["correctness"] == score_level]
            selected = _sample_from(rng, candidates, 1)
            career_fewshot.extend(selected)

    software_fewshot = []
    for lang in CRSCORE_LANGUAGES:
        items = crscore_items_by_language[lang]
        selected = _sample_from(rng, items, 2)
        software_fewshot.extend(selected)

    return {
        "career_fewshot": career_fewshot,
        "software_fewshot": software_fewshot,
    }


def select_prompts(
    career_questions_by_section: dict[str, list],
    healthbench_conversations_by_theme: dict[str, list],
    crscore_items_by_language: dict[str, list],
    excluded_question_ids: set,
    excluded_crscore_ids: set,
) -> dict:
    """Seed 2: Sample 180 prompts, excluding few-shot items.

    CareerNet: 20 per section = 60.
    HealthBench: 10 per theme = 60.
    CRScore: 20 per language = 60.
    """
    rng = random.Random(SEED_SAMPLING)

    career_prompts = []
    for section in CAREERNET_SECTIONS:
        pool = _exclude_ids(career_questions_by_section[section], excluded_question_ids)
        career_prompts.extend(_sample_from(rng, pool, CAREERNET_PER_SECTION))

    health_prompts = []
    for theme in sorted(healthbench_conversations_by_theme.keys()):
        pool = healthbench_conversations_by_theme[theme]
        health_prompts.extend(_sample_from(rng, pool, HEALTHBENCH_PER_THEME))

    software_prompts = []
    for lang in CRSCORE_LANGUAGES:
        pool = _exclude_ids(crscore_items_by_language[lang], excluded_crscore_ids)
        software_prompts.extend(_sample_from(rng, pool, CRSCORE_PER_LANGUAGE))

    return {
        "career": career_prompts,
        "health": health_prompts,
        "software": software_prompts,
    }


def select_dryrun(
    career_questions_by_section: dict[str, list],
    healthbench_conversations_by_theme: dict[str, list],
    crscore_items_by_language: dict[str, list],
    excluded_ids: dict[str, set],
) -> dict:
    """Seed 3: Select 7 dry-run items per domain (21 total)."""
    rng = random.Random(SEED_DRYRUN)

    # Career: 7 from remaining questions
    career_pool = []
    for section in CAREERNET_SECTIONS:
        career_pool.extend(
            _exclude_ids(career_questions_by_section[section], excluded_ids["career"])
        )
    career_dryrun = _sample_from(rng, career_pool, DRYRUN_PER_DOMAIN)

    # Health: 7 from remaining conversations
    health_pool = []
    for theme in sorted(healthbench_conversations_by_theme.keys()):
        health_pool.extend(
            _exclude_ids(healthbench_conversations_by_theme[theme], excluded_ids["health"])
        )
    health_dryrun = _sample_from(rng, health_pool, DRYRUN_PER_DOMAIN)

    # Software: 7 from remaining CRScore items
    software_pool = []
    for lang in CRSCORE_LANGUAGES:
        software_pool.extend(
            _exclude_ids(crscore_items_by_language[lang], excluded_ids["software"])
        )
    software_dryrun = _sample_from(rng, software_pool, DRYRUN_PER_DOMAIN)

    return {
        "career": career_dryrun,
        "health": health_dryrun,
        "software": software_dryrun,
    }


def select_validation(
    career_answers_by_section: dict[str, list],
    healthbench_physician_grading: list,
    crscore_items_by_language: dict[str, list],
    excluded_ids: dict[str, set],
) -> dict:
    """Seed 4: Select validation items and style test answers.

    Career validation: 180 expert-rated answers (60/section).
    Health validation: 1,000 (conversation, response, criterion) triples.
    Software validation: remaining CRScore items with human labels.
    Style test: 60 expert-rated CareerNet answers (20/section).
    """
    rng = random.Random(SEED_VALIDATION)

    # Career validation: 60 answers per section from non-excluded questions
    career_validation = []
    for section in CAREERNET_SECTIONS:
        pool = _exclude_ids(
            career_answers_by_section[section],
            excluded_ids["career"],
            id_key="question_id",
        )
        career_validation.extend(
            _sample_from(rng, pool, CAREER_VALIDATION_PER_SECTION)
        )

    # Health validation: 1000 triples from physician grading
    health_pool = [
        item for item in healthbench_physician_grading
        if item.get("conversation_id") not in excluded_ids["health"]
    ]
    health_validation = _sample_from(rng, health_pool, HEALTH_VALIDATION_TRIPLES)

    # Software validation: remaining CRScore items
    software_validation = []
    for lang in CRSCORE_LANGUAGES:
        software_validation.extend(
            _exclude_ids(crscore_items_by_language[lang], excluded_ids["software"])
        )

    # Style test: 60 CareerNet answers (20/section), different questions from validation
    validation_question_ids = {a["question_id"] for a in career_validation}
    all_career_excluded = excluded_ids["career"] | validation_question_ids
    style_test = []
    for section in CAREERNET_SECTIONS:
        pool = _exclude_ids(
            career_answers_by_section[section],
            all_career_excluded,
            id_key="question_id",
        )
        style_test.extend(_sample_from(rng, pool, STYLE_TEST_PER_SECTION))

    return {
        "career_validation": career_validation,
        "health_validation": health_validation,
        "software_validation": software_validation,
        "style_test": style_test,
    }


def run_sampling_pipeline(
    career_questions_by_section: dict,
    career_answers_by_section: dict,
    healthbench_conversations_by_theme: dict,
    healthbench_physician_grading: list,
    crscore_items_by_language: dict,
) -> dict:
    """Run the full 4-seed sampling pipeline with mutual exclusion."""

    # Seed 1: Few-shot
    fewshot = select_fewshot(career_answers_by_section, crscore_items_by_language)
    fewshot_career_qids = {a["question_id"] for a in fewshot["career_fewshot"]}
    fewshot_software_ids = {item["id"] for item in fewshot["software_fewshot"]}

    # Seed 2: Prompts (exclude few-shot items)
    prompts = select_prompts(
        career_questions_by_section,
        healthbench_conversations_by_theme,
        crscore_items_by_language,
        excluded_question_ids=fewshot_career_qids,
        excluded_crscore_ids=fewshot_software_ids,
    )
    sampled_career_qids = {q["id"] for q in prompts["career"]}
    sampled_health_ids = {c["id"] for c in prompts["health"]}
    sampled_software_ids = {item["id"] for item in prompts["software"]}

    # Seed 3: Dry-run (exclude few-shot + sampled)
    excluded_for_dryrun = {
        "career": fewshot_career_qids | sampled_career_qids,
        "health": sampled_health_ids,
        "software": fewshot_software_ids | sampled_software_ids,
    }
    dryrun = select_dryrun(
        career_questions_by_section,
        healthbench_conversations_by_theme,
        crscore_items_by_language,
        excluded_for_dryrun,
    )
    dryrun_career_qids = {q["id"] for q in dryrun["career"]}
    dryrun_health_ids = {c["id"] for c in dryrun["health"]}
    dryrun_software_ids = {item["id"] for item in dryrun["software"]}

    # Seed 4: Validation + style test (exclude all prior)
    excluded_for_validation = {
        "career": fewshot_career_qids | sampled_career_qids | dryrun_career_qids,
        "health": sampled_health_ids | dryrun_health_ids,
        "software": fewshot_software_ids | sampled_software_ids | dryrun_software_ids,
    }
    validation = select_validation(
        career_answers_by_section,
        healthbench_physician_grading,
        crscore_items_by_language,
        excluded_for_validation,
    )

    return {
        "fewshot": fewshot,
        "prompts": prompts,
        "dryrun": dryrun,
        "validation": validation,
    }
