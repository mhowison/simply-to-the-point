"""Software engineering judge for CRScore code review evaluation.

Two-part judgment:
  Coverage: does the review address each curated issue?
  Claim accuracy: is each review claim correct?
  Score = harmonic mean of coverage and claim accuracy.

Includes 6 worked examples (2/language) — content requires manual annotation
by two professional developers. Template is ready, examples are placeholders.
"""

JUDGE_INSTRUCTIONS = """\
You are an expert software engineer evaluating the quality of a code review.

You will be given:
1. A code diff
2. A list of known issues that a good review should cover
3. The review to evaluate

Evaluate the review on two dimensions:

**Coverage**: For each known issue, determine whether the review addresses it \
(even if phrased differently). Report each as "covered" or "not covered".

**Claim accuracy**: For each distinct claim in the review, determine whether \
it is correct. Report each as "correct" or "incorrect".

Respond with ONLY a JSON object with two keys:
- "coverage": a list of booleans, one per known issue (true if covered)
- "claims": a list of booleans, one per review claim (true if correct)
"""

# Placeholder for 6 worked examples (2 per language).
# These require manual annotation by two professional developers.
# Format: list of dicts with keys:
#   language, diff, issues, review, coverage, claims
WORKED_EXAMPLES: list[dict] = []


def build_judge_prompt(
    diff: str,
    issues: list[str],
    review_text: str,
    fewshot_examples: list[dict] | None = None,
) -> list[dict]:
    """Build the software judge prompt.

    Args:
        diff: The code diff.
        issues: Human-curated list of issues the review should cover.
        review_text: The uncleaned LLM review to judge.
        fewshot_examples: Worked examples with annotated coverage and claims.
    """
    messages = [{"role": "user", "content": JUDGE_INSTRUCTIONS}]

    examples = fewshot_examples if fewshot_examples else WORKED_EXAMPLES
    for ex in examples:
        # User turn: example
        example_prompt = _format_review_task(ex["diff"], ex["issues"], ex["review"])
        messages.append({"role": "user", "content": example_prompt})
        # Assistant turn: example judgment
        import json
        messages.append({
            "role": "assistant",
            "content": json.dumps({
                "coverage": ex["coverage"],
                "claims": ex["claims"],
            }),
        })

    # Actual item to judge
    messages.append({
        "role": "user",
        "content": _format_review_task(diff, issues, review_text),
    })

    return messages


def _format_review_task(diff: str, issues: list[str], review: str) -> str:
    """Format a code review task for judging."""
    issues_text = "\n".join(f"{i+1}. {issue}" for i, issue in enumerate(issues))
    return (
        f"**Code Diff:**\n```\n{diff}\n```\n\n"
        f"**Known Issues:**\n{issues_text}\n\n"
        f"**Review:**\n{review}"
    )


def compute_score(coverage: list[bool], claims: list[bool]) -> dict:
    """Compute harmonic mean of coverage rate and claim accuracy.

    Returns dict with score, coverage_rate, claim_accuracy.
    """
    coverage_rate = sum(coverage) / len(coverage) if coverage else 0.0
    claim_accuracy = sum(claims) / len(claims) if claims else 0.0

    if coverage_rate + claim_accuracy > 0:
        score = 2 * coverage_rate * claim_accuracy / (coverage_rate + claim_accuracy)
    else:
        score = 0.0

    return {
        "score": score,
        "coverage_rate": coverage_rate,
        "claim_accuracy": claim_accuracy,
    }


def parse_judge_response(response_text: str) -> dict:
    """Parse judge JSON response."""
    import json
    try:
        raw = json.loads(response_text.strip())
        return {
            "coverage": [bool(x) for x in raw["coverage"]],
            "claims": [bool(x) for x in raw["claims"]],
        }
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        raise ValueError(f"Failed to parse judge response: {e}") from e
