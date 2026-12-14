"""Download all three datasets to data/raw/."""

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW_DIR


CAREERNET_URL = (
    "https://raw.githubusercontent.com/RenaissancePhilanthropy/careernet-data/"
    "v1.1/Datasets/{domain}_public_v1.1.csv"
)

# CareerNet domain file -> section name in config.CAREERNET_SECTIONS
CAREERNET_DOMAINS = {
    "general": "general/reskilling",
    "technology": "computer science",
    "health": "allied health",
}


def _rating(value: str) -> int:
    """Parse a CareerNet rating like '4 - Fully Correct' to its 1-4 level."""
    return int(value.split(" - ", 1)[0])


def download_careernet():
    """Download CareerNet v1.1 from GitHub, one JSON file per question."""
    import csv
    import io

    import requests

    print("Downloading CareerNet...")
    out_dir = RAW_DIR / "careernet"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(sys.maxsize)

    for domain, section in CAREERNET_DOMAINS.items():
        resp = requests.get(CAREERNET_URL.format(domain=domain), timeout=120)
        resp.raise_for_status()
        text = resp.content.decode("utf-8")
        (out_dir / f"{domain}_public_v1.1.csv").write_text(text, encoding="utf-8")

        # The CSV has one row per answer; group answers under their question.
        questions = {}
        for row in csv.DictReader(io.StringIO(text)):
            q = questions.setdefault(row["question_id"], {
                "id": row["question_id"],
                "title": row["question_title"],
                "body": row["question_body"],
                "tags": row["question_tagnames"],
                "split": row["Split"],
                "answers": [],
            })
            q["answers"].append({
                "id": row["answer_id"],
                "text": row["answer_body"],
                "expert_ratings": {
                    "correctness": _rating(row["correctness"]),
                    "completeness": _rating(row["completeness"]),
                    "coherence": _rating(row["coherency"]),
                },
            })

        section_dir = out_dir / section.replace("/", "_")
        section_dir.mkdir(parents=True, exist_ok=True)
        for q in questions.values():
            with open(section_dir / f"{q['id']}.json", "w", encoding="utf-8") as f:
                json.dump(q, f, ensure_ascii=False, indent=2)
        n_answers = sum(len(q["answers"]) for q in questions.values())
        print(f"  {section}: {len(questions)} questions, {n_answers} answers")

    print(f"  Saved to {out_dir}")


HEALTHBENCH_URL = (
    "https://huggingface.co/datasets/openai/healthbench/resolve/"
    "40ee1968852fc57f625934251ac22be47077a8fb/{name}"
)
HEALTHBENCH_EVAL = "2025-05-07-06-14-12_oss_eval.jsonl"
HEALTHBENCH_META_EVAL = "2025-05-07-06-14-12_oss_meta_eval.jsonl"


def _get_text(url: str) -> str:
    import requests

    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    return resp.content.decode("utf-8")


def _tag_value(tags: list, prefix: str) -> str:
    """Return the value of the first 'prefix:value' tag, or ''."""
    for tag in tags:
        if tag.startswith(prefix + ":"):
            return tag.split(":", 1)[1]
    return ""


def download_healthbench():
    """Download the full HealthBench set and physician grading data."""
    print("Downloading HealthBench...")
    out_dir = RAW_DIR / "healthbench"
    out_dir.mkdir(parents=True, exist_ok=True)

    text = _get_text(HEALTHBENCH_URL.format(name=HEALTHBENCH_EVAL))
    (out_dir / HEALTHBENCH_EVAL).write_text(text, encoding="utf-8")
    records = []
    for line in text.splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        records.append({
            "id": raw["prompt_id"],
            "theme": _tag_value(raw["example_tags"], "theme"),
            "messages": raw["prompt"],
            "rubric": [
                {**c, "axis": _tag_value(c["tags"], "axis")}
                for c in raw["rubrics"]
            ],
            "example_tags": raw["example_tags"],
        })
    with open(out_dir / "healthbench.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"  Downloaded {len(records)} conversations")

    text = _get_text(HEALTHBENCH_URL.format(name=HEALTHBENCH_META_EVAL))
    (out_dir / HEALTHBENCH_META_EVAL).write_text(text, encoding="utf-8")
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    with open(out_dir / "physician_grading.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"  Downloaded {len(records)} physician grading records")


CRSCORE_URL = (
    "https://raw.githubusercontent.com/atharva-naik/CRScore/"
    "3e45426a1eff7ca6b60b7c08813a9b717a3ad20f/human_study/phase2/{name}"
)

# CRScore file prefix -> language name in config.CRSCORE_LANGUAGES
CRSCORE_PREFIXES = {"py": "python", "java": "java", "js": "javascript"}

# Each item was annotated by one of these two annotators.
CRSCORE_ANNOTATORS = ["atharva", "marcus"]


def _crscore_blocks(text: str) -> list[list[dict]]:
    """Split a CRScore annotation CSV into one block of rows per code change.

    The first row of each block carries the diff; every row carries one
    pseudo-reference claim (if any) and one review with its human ratings.
    """
    import csv
    import io

    blocks = []
    for row in csv.DictReader(io.StringIO(text)):
        if row["index"]:
            blocks.append([])
        blocks[-1].append(row)
    return blocks


def _crscore_id(value: str) -> str:
    return str(int(float(value)))


def download_crscore():
    """Download CRScore's annotated subset (phase 2 human study)."""
    import csv

    print("Downloading CRScore...")
    out_dir = RAW_DIR / "crscore"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(sys.maxsize)

    for prefix, lang in CRSCORE_PREFIXES.items():
        by_annotator = {}
        for annotator in CRSCORE_ANNOTATORS:
            name = f"{prefix}_{annotator}_review_qual_final.csv"
            text = _get_text(CRSCORE_URL.format(name=name))
            (out_dir / name).write_text(text, encoding="utf-8")
            by_annotator[annotator] = _crscore_blocks(text)

        name = f"{prefix}_missing_additional_claims.csv"
        text = _get_text(CRSCORE_URL.format(name=name))
        (out_dir / name).write_text(text, encoding="utf-8")
        additional = {}
        if text.strip():
            for row in csv.DictReader(io.StringIO(text)):
                claim = row["additional claims"].strip()
                if claim:
                    additional.setdefault(_crscore_id(row["index"]), []).append(claim)

        records = []
        for blocks in zip(*by_annotator.values()):
            # Keep the copy of the block that its annotator filled in.
            annotator, block = next(
                ((a, b) for a, b in zip(by_annotator, blocks)
                 if any(r["Rel (F)"] for r in b)),
                (None, blocks[0]),
            )
            head = block[0]
            item_id = _crscore_id(head["index"])
            claims = [
                {
                    "claim_no": int(r["claim_no"]),
                    "text": r["claim"].strip(),
                    "type": r["type"],
                    "necessary": r["necessary?"],
                }
                for r in block if r["claim"].strip()
            ]
            reviews = [
                {
                    "system": r["system"],
                    "text": r["review"],
                    "claims_addressed": r["claims addressed"],
                    "conciseness": r["Con (P)"],
                    "comprehensiveness": r["Comp (R)"],
                    "relevance": r["Rel (F)"],
                }
                for r in block
            ]
            records.append({
                "id": item_id,
                "diff": head["diff"],
                "old_file": head["old_file"],
                "new_file": head["new_file"],
                "annotator": annotator,
                "claims": claims,
                "additional_claims": additional.get(item_id, []),
                "issues": [c["text"] for c in claims] + additional.get(item_id, []),
                "reviews": reviews,
            })

        with open(out_dir / f"{lang}.json", "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        n_annotated = sum(1 for r in records if r["annotator"])
        print(f"  {lang}: {len(records)} items ({n_annotated} annotated)")

    print(f"  Saved to {out_dir}")


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_careernet()
    download_healthbench()
    download_crscore()
    print("\nDone.")
