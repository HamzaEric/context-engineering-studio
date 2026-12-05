from src.tokens import count_message_tokens


def build_pinned_messages(
    system_prompt: str,
    pinned_facts: list[str],
) -> tuple[list[dict[str, str]], int, str]:
    """
    Build the fixed prefix messages that sit at the very start of the prompt.
    Because these never move or change mid-session, OpenAI can cache them.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt}
    ]
    total_tokens = count_message_tokens("system", system_prompt)

    pinned_preview = "None"
    if pinned_facts:
        facts_lines = "\n".join(f"- {fact}" for fact in pinned_facts)
        pinned_content = f"Pinned Critical Facts (Never Evict):\n{facts_lines}"
        messages.append({"role": "system", "content": pinned_content})
        total_tokens += count_message_tokens("system", pinned_content)
        pinned_preview = pinned_content

    return messages, total_tokens, pinned_preview