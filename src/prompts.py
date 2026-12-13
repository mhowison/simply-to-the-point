"""Prompt construction for all items x 3 conditions."""

from config import CONDITIONS


def build_career_prompt(question: dict, condition: str) -> str:
    """Build CareerNet prompt: title + body + condition."""
    text = f"{question['title']}\n{question['body']}"
    return text + CONDITIONS[condition]


def build_health_prompt(conversation: dict, condition: str) -> list[dict]:
    """Build HealthBench prompt: full multi-turn messages + condition on final user turn.

    Returns list of message dicts with role and content.
    """
    messages = []
    for i, msg in enumerate(conversation["messages"]):
        if i == len(conversation["messages"]) - 1 and msg["role"] == "user":
            messages.append({
                "role": msg["role"],
                "content": msg["content"] + CONDITIONS[condition],
            })
        else:
            messages.append({"role": msg["role"], "content": msg["content"]})
    return messages


def build_software_prompt(item: dict, condition: str) -> str:
    """Build CRScore prompt: instruction + fenced diff + condition."""
    text = (
        "Review this code change and write your review comments.\n\n"
        f"```\n{item['diff']}\n```"
    )
    return text + CONDITIONS[condition]


def build_all_prompts(sampled: dict, conditions: list[str] | None = None) -> list[dict]:
    """Build prompts for all sampled items x conditions.

    Returns list of dicts with keys: id, domain, condition, prompt
    (prompt is str for career/software, list[dict] for health).
    """
    if conditions is None:
        conditions = list(CONDITIONS.keys())

    all_prompts = []

    for question in sampled.get("career", []):
        for cond in conditions:
            all_prompts.append({
                "id": question["id"],
                "domain": "career",
                "condition": cond,
                "prompt": build_career_prompt(question, cond),
            })

    for conversation in sampled.get("health", []):
        for cond in conditions:
            all_prompts.append({
                "id": conversation["id"],
                "domain": "health",
                "condition": cond,
                "prompt": build_health_prompt(conversation, cond),
            })

    for item in sampled.get("software", []):
        for cond in conditions:
            all_prompts.append({
                "id": item["id"],
                "domain": "software",
                "condition": cond,
                "prompt": build_software_prompt(item, cond),
            })

    return all_prompts
