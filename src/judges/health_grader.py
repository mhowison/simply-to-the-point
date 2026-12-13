"""HealthBench grader replicating official grading from OpenAI's simple-evals.

Uses Claude Opus 5.5 instead of GPT-4.1.
Score = points_earned / max_positive_points, clipped to [0, 1].
"""


def build_grader_prompt(
    conversation: list[dict],
    response_text: str,
    rubric: list[dict],
) -> list[dict]:
    """Build the HealthBench grader prompt.

    Replicates the official grading approach: for each criterion in the rubric,
    ask the grader whether the response meets it.

    Args:
        conversation: List of message dicts (the original conversation).
        response_text: The uncleaned LLM response to grade.
        rubric: List of rubric criteria dicts with keys:
            criterion, points, axis (optional).
    """
    conversation_text = _format_conversation(conversation)
    rubric_text = _format_rubric(rubric)

    prompt = f"""\
You are a physician grading an AI assistant's response to a health-related conversation.

**Conversation:**
{conversation_text}

**AI Response:**
{response_text}

**Grading Rubric:**
{rubric_text}

For each criterion, determine whether the response meets it. \
Respond with ONLY a JSON object where keys are criterion indices (0-indexed) \
and values are booleans (true if met, false if not met).
"""
    return [{"role": "user", "content": prompt}]


def _format_conversation(messages: list[dict]) -> str:
    """Format conversation messages for display."""
    parts = []
    for msg in messages:
        role = msg["role"].capitalize()
        parts.append(f"{role}: {msg['content']}")
    return "\n\n".join(parts)


def _format_rubric(rubric: list[dict]) -> str:
    """Format rubric criteria for display."""
    parts = []
    for i, criterion in enumerate(rubric):
        points = criterion.get("points", 1)
        axis = criterion.get("axis", "")
        axis_str = f" [{axis}]" if axis else ""
        parts.append(f"{i}. ({points:+d} pts{axis_str}) {criterion['criterion']}")
    return "\n".join(parts)


def compute_score(rubric: list[dict], criteria_met: dict[int, bool]) -> dict:
    """Compute HealthBench score from rubric and grader decisions.

    Returns dict with:
        score: points_earned / max_positive_points, clipped to [0, 1]
        points_earned: sum of points for met criteria
        max_positive_points: sum of positive-point criteria
        accuracy_score: subscore for accuracy axis
        completeness_score: subscore for completeness axis
    """
    max_positive = sum(c["points"] for c in rubric if c.get("points", 0) > 0)
    points_earned = 0

    axis_points = {}
    axis_max = {}

    for i, criterion in enumerate(rubric):
        points = criterion.get("points", 0)
        axis = criterion.get("axis", "other")
        met = criteria_met.get(i, False)

        if met:
            points_earned += points

        # Track axis subscores (positive criteria only)
        if points > 0:
            axis_max.setdefault(axis, 0)
            axis_max[axis] += points
            if met:
                axis_points.setdefault(axis, 0)
                axis_points[axis] += points

    score = points_earned / max_positive if max_positive > 0 else 0.0
    score = max(0.0, min(1.0, score))

    result = {
        "score": score,
        "points_earned": points_earned,
        "max_positive_points": max_positive,
    }

    for axis_name in ("accuracy", "completeness"):
        if axis_name in axis_max and axis_max[axis_name] > 0:
            result[f"{axis_name}_score"] = (
                axis_points.get(axis_name, 0) / axis_max[axis_name]
            )
        else:
            result[f"{axis_name}_score"] = None

    return result


def parse_grader_response(response_text: str, rubric: list[dict]) -> dict[int, bool]:
    """Parse grader JSON response into criteria_met dict."""
    import json
    try:
        raw = json.loads(response_text.strip())
        return {int(k): bool(v) for k, v in raw.items()}
    except (json.JSONDecodeError, ValueError) as e:
        raise ValueError(f"Failed to parse grader response: {e}") from e
