"""Career counseling judge using CareerNet's 4-point rating scale.

Scores correctness, completeness, and coherence.
Correctness rescaled to 0-1: (score - 1) / 3.
"""

RATING_INSTRUCTIONS = """\
You are an expert career counselor evaluating the quality of career advice. \
Rate the following answer on three dimensions using a 4-point scale (1-4):

**Correctness** (1-4):
1 = Incorrect or misleading advice
2 = Partially correct but with significant errors
3 = Mostly correct with minor issues
4 = Fully correct and accurate advice

**Completeness** (1-4):
1 = Missing most relevant information
2 = Covers some relevant points but major gaps
3 = Covers most relevant points with minor gaps
4 = Comprehensive coverage of all relevant points

**Coherence** (1-4):
1 = Disorganized, hard to follow
2 = Somewhat organized but could be clearer
3 = Well organized with minor issues
4 = Clear, logical, and well-structured

Respond with ONLY a JSON object with keys "correctness", "completeness", "coherence", \
each with an integer value from 1 to 4.
"""


def build_judge_prompt(
    question_title: str,
    question_body: str,
    answer_text: str,
    fewshot_examples: list[dict] | None = None,
) -> list[dict]:
    """Build the career judge prompt with optional few-shot examples.

    Args:
        question_title: CareerNet question title.
        question_body: CareerNet question body.
        answer_text: The uncleaned LLM response to judge.
        fewshot_examples: List of dicts with keys: question_title, question_body,
            answer_text, correctness, completeness, coherence.

    Returns list of messages for the judge LLM.
    """
    messages = [{"role": "user", "content": RATING_INSTRUCTIONS}]

    if fewshot_examples:
        for ex in fewshot_examples:
            # User turn: example question + answer
            example_prompt = _format_qa(
                ex["question_title"], ex["question_body"], ex["answer_text"]
            )
            messages.append({"role": "user", "content": example_prompt})
            # Assistant turn: example ratings
            messages.append({
                "role": "assistant",
                "content": (
                    f'{{"correctness": {ex["correctness"]}, '
                    f'"completeness": {ex["completeness"]}, '
                    f'"coherence": {ex["coherence"]}}}'
                ),
            })

    # The actual item to judge
    messages.append({
        "role": "user",
        "content": _format_qa(question_title, question_body, answer_text),
    })

    return messages


def _format_qa(title: str, body: str, answer: str) -> str:
    """Format a question-answer pair for judging."""
    return f"**Question:** {title}\n{body}\n\n**Answer:**\n{answer}"


def rescale_correctness(score: int) -> float:
    """Rescale 4-point correctness to 0-1: (score - 1) / 3."""
    return (score - 1) / 3


def parse_judge_response(response_text: str) -> dict:
    """Parse judge JSON response into scores dict."""
    import json
    try:
        scores = json.loads(response_text.strip())
        return {
            "correctness": int(scores["correctness"]),
            "completeness": int(scores["completeness"]),
            "coherence": int(scores["coherence"]),
            "correctness_scaled": rescale_correctness(int(scores["correctness"])),
        }
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        raise ValueError(f"Failed to parse judge response: {e}") from e
