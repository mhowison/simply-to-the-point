"""Generate study and dry-run prompts; persist to data/processed/prompts.json."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR
from src.prompts import build_all_prompts


def main():
    # Load sampling results
    sampling_path = PROCESSED_DIR / "sampling_results.json"
    with open(sampling_path, encoding="utf-8") as f:
        results = json.load(f)

    # Build study prompts (180 items x 3 conditions = 540)
    print("Building study prompts...")
    study_prompts = build_all_prompts(results["prompts"])
    print(f"  Generated {len(study_prompts)} study prompts")

    # Build dry-run prompts (21 items x 3 conditions = 63)
    print("Building dry-run prompts...")
    dryrun_prompts = build_all_prompts(results["dryrun"])
    print(f"  Generated {len(dryrun_prompts)} dry-run prompts")

    # Verify counts
    assert len(study_prompts) == 540, f"Expected 540 study prompts, got {len(study_prompts)}"
    assert len(dryrun_prompts) == 63, f"Expected 63 dry-run prompts, got {len(dryrun_prompts)}"

    # Save
    output = {
        "study_prompts": study_prompts,
        "dryrun_prompts": dryrun_prompts,
    }
    output_path = PROCESSED_DIR / "prompts.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {output_path}")

    # Spot-check
    print("\nSpot-check (first prompt per domain/condition):")
    seen = set()
    for p in study_prompts:
        key = (p["domain"], p["condition"])
        if key not in seen:
            seen.add(key)
            prompt_preview = str(p["prompt"])[:100] + "..."
            print(f"  {p['domain']}/{p['condition']}: {prompt_preview}")


if __name__ == "__main__":
    main()
