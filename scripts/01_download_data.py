"""Download all three datasets to data/raw/."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW_DIR


def download_careernet():
    """Download CareerNet dataset from HuggingFace."""
    from datasets import load_dataset

    print("Downloading CareerNet...")
    ds = load_dataset("lestersoriano/careernet")
    out_dir = RAW_DIR / "careernet"

    for section_name in ["general_reskilling", "computer_science", "allied_health"]:
        section_dir = out_dir / section_name
        section_dir.mkdir(parents=True, exist_ok=True)

        if section_name in ds:
            split = ds[section_name]
        else:
            # Try to find section in the dataset
            for split_name in ds:
                split = ds[split_name]
                break

        for i, row in enumerate(split):
            record = dict(row)
            record["id"] = record.get("id", f"{section_name}_{i}")
            with open(section_dir / f"{record['id']}.json", "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)

    print(f"  Saved to {out_dir}")


def download_healthbench():
    """Download HealthBench from OpenAI's simple-evals repo."""
    import requests

    print("Downloading HealthBench...")
    out_dir = RAW_DIR / "healthbench"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Main dataset
    url = "https://raw.githubusercontent.com/openai/simple-evals/main/healthbench/healthbench_hard.jsonl"
    resp = requests.get(url, timeout=60)
    if resp.status_code == 200:
        records = [json.loads(line) for line in resp.text.strip().split("\n") if line.strip()]
        with open(out_dir / "healthbench.json", "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        print(f"  Downloaded {len(records)} conversations")
    else:
        print(f"  Warning: Could not download healthbench ({resp.status_code})")
        # Try alternative URLs
        for variant in ["healthbench.jsonl", "healthbench_full.jsonl"]:
            alt_url = f"https://raw.githubusercontent.com/openai/simple-evals/main/healthbench/{variant}"
            resp = requests.get(alt_url, timeout=60)
            if resp.status_code == 200:
                records = [json.loads(line) for line in resp.text.strip().split("\n") if line.strip()]
                with open(out_dir / "healthbench.json", "w", encoding="utf-8") as f:
                    json.dump(records, f, ensure_ascii=False, indent=2)
                print(f"  Downloaded {len(records)} conversations from {variant}")
                break

    # Physician grading data
    grading_url = "https://raw.githubusercontent.com/openai/simple-evals/main/healthbench/physician_grading.jsonl"
    resp = requests.get(grading_url, timeout=60)
    if resp.status_code == 200:
        records = [json.loads(line) for line in resp.text.strip().split("\n") if line.strip()]
        with open(out_dir / "physician_grading.json", "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        print(f"  Downloaded {len(records)} physician grading records")


def download_crscore():
    """Download CRScore annotated subset."""
    import requests

    print("Downloading CRScore...")
    out_dir = RAW_DIR / "crscore"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_url = "https://raw.githubusercontent.com/Rubén/CRScore/main/data/annotated"
    # CRScore data may need to be downloaded from the actual repository
    # Placeholder: the actual URLs depend on the repository structure
    for lang in ["python", "java", "javascript"]:
        url = f"{base_url}/{lang}.json"
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 200:
                records = resp.json()
                with open(out_dir / f"{lang}.json", "w", encoding="utf-8") as f:
                    json.dump(records, f, ensure_ascii=False, indent=2)
                print(f"  Downloaded {len(records)} {lang} items")
            else:
                print(f"  Warning: Could not download {lang} data ({resp.status_code})")
        except Exception as e:
            print(f"  Warning: Error downloading {lang}: {e}")

    print(f"  Saved to {out_dir}")


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_careernet()
    download_healthbench()
    download_crscore()
    print("\nDone.")
