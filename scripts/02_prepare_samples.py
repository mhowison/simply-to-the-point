"""Run sampling pipeline and persist to data/processed/."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    PROCESSED_DIR, CAREERNET_PER_SECTION, HEALTHBENCH_PER_THEME,
    CRSCORE_PER_LANGUAGE, DRYRUN_PER_DOMAIN, CAREERNET_SECTIONS,
    CRSCORE_LANGUAGES,
)
from src.datasets.careernet import load_careernet, get_questions_by_section, get_answers_by_section
from src.datasets.healthbench import load_healthbench, get_conversations_by_theme
from src.datasets.crscore import load_crscore, get_items_by_language
from src.sampling import run_sampling_pipeline


def main():
    # Load datasets
    print("Loading datasets...")
    career_data = load_careernet()
    health_data = load_healthbench()
    crscore_data = load_crscore()

    career_questions_by_section = get_questions_by_section(career_data["questions"])
    career_answers_by_section = get_answers_by_section(career_data["answers"])
    health_conversations_by_theme = get_conversations_by_theme(health_data["conversations"])
    crscore_items_by_language = get_items_by_language(crscore_data["items"])

    # Print pool sizes
    print("\nPool sizes:")
    for section, items in career_questions_by_section.items():
        print(f"  CareerNet {section}: {len(items)} questions")
    for theme, items in health_conversations_by_theme.items():
        print(f"  HealthBench {theme}: {len(items)} conversations")
    for lang, items in crscore_items_by_language.items():
        print(f"  CRScore {lang}: {len(items)} items")

    # Run pipeline
    print("\nRunning sampling pipeline...")
    results = run_sampling_pipeline(
        career_questions_by_section,
        career_answers_by_section,
        health_conversations_by_theme,
        health_data["physician_grading"],
        crscore_items_by_language,
    )

    # Verify counts
    print("\nVerifying counts...")
    _verify_counts(results)

    # Verify no overlap
    print("Verifying no overlap...")
    _verify_no_overlap(results)

    # Save
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / "sampling_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nSaved to {output_path}")


def _verify_counts(results):
    fewshot = results["fewshot"]
    assert len(fewshot["career_fewshot"]) == 12, f"Expected 12 career fewshot, got {len(fewshot['career_fewshot'])}"
    assert len(fewshot["software_fewshot"]) == 6, f"Expected 6 software fewshot, got {len(fewshot['software_fewshot'])}"

    prompts = results["prompts"]
    assert len(prompts["career"]) == 60, f"Expected 60 career prompts, got {len(prompts['career'])}"
    assert len(prompts["health"]) == 60, f"Expected 60 health prompts, got {len(prompts['health'])}"
    assert len(prompts["software"]) == 60, f"Expected 60 software prompts, got {len(prompts['software'])}"

    dryrun = results["dryrun"]
    for domain in ("career", "health", "software"):
        assert len(dryrun[domain]) == DRYRUN_PER_DOMAIN, f"Expected {DRYRUN_PER_DOMAIN} dryrun {domain}, got {len(dryrun[domain])}"

    validation = results["validation"]
    assert len(validation["career_validation"]) == 180, f"Expected 180 career validation, got {len(validation['career_validation'])}"
    assert len(validation["health_validation"]) == 1000, f"Expected 1000 health validation, got {len(validation['health_validation'])}"
    assert len(validation["style_test"]) == 60, f"Expected 60 style test, got {len(validation['style_test'])}"

    print("  All counts correct.")


def _verify_no_overlap(results):
    # Collect all IDs by selection stage
    fewshot_career_qids = {a["question_id"] for a in results["fewshot"]["career_fewshot"]}
    fewshot_software_ids = {item["id"] for item in results["fewshot"]["software_fewshot"]}

    sampled_career_ids = {q["id"] for q in results["prompts"]["career"]}
    sampled_health_ids = {c["id"] for c in results["prompts"]["health"]}
    sampled_software_ids = {item["id"] for item in results["prompts"]["software"]}

    dryrun_career_ids = {q["id"] for q in results["dryrun"]["career"]}
    dryrun_health_ids = {c["id"] for c in results["dryrun"]["health"]}
    dryrun_software_ids = {item["id"] for item in results["dryrun"]["software"]}

    # Career: fewshot questions vs sampled vs dryrun
    assert not (fewshot_career_qids & sampled_career_ids), "Career fewshot/sampled overlap"
    assert not (fewshot_career_qids & dryrun_career_ids), "Career fewshot/dryrun overlap"
    assert not (sampled_career_ids & dryrun_career_ids), "Career sampled/dryrun overlap"

    # Health: sampled vs dryrun
    assert not (sampled_health_ids & dryrun_health_ids), "Health sampled/dryrun overlap"

    # Software: fewshot vs sampled vs dryrun
    assert not (fewshot_software_ids & sampled_software_ids), "Software fewshot/sampled overlap"
    assert not (fewshot_software_ids & dryrun_software_ids), "Software fewshot/dryrun overlap"
    assert not (sampled_software_ids & dryrun_software_ids), "Software sampled/dryrun overlap"

    print("  No overlaps detected.")


if __name__ == "__main__":
    main()
