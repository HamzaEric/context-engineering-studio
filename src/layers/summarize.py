from openai import AsyncOpenAI
from src.models import Turn
from src.tokens import count_message_tokens, slice_tokens


def attach_summary_with_backpressure(
    summary_text: str,
    window_turns: list[Turn],
    capped_tools: dict[int, str],
    available_budget: int,
    max_summary_tokens: int = 180,
) -> tuple[dict[str, str] | None, list[Turn], int, int]:
    """
    Attach the periodic rolling summary.
    If adding the summary pushes (summary + window_turns) over `available_budget`,
    evict the oldest turn(s) from `window_turns` until everything fits cleanly.
    Returns: (summary_msg, adjusted_window_turns, summary_tokens, window_tokens)
    """
    # Calculate current window cost
    window_tokens = sum(
        count_message_tokens("user", t.format_text(tool_override=capped_tools.get(t.index)))
        for t in window_turns
    )

    if not summary_text.strip():
        return None, window_turns, 0, window_tokens

    clipped_summary = slice_tokens(summary_text.strip(), max_summary_tokens)
    summary_content = f"Rolling Summary of Earlier History:\n{clipped_summary}"
    summary_tokens = count_message_tokens("system", summary_content)

    # Back-pressure loop: evict oldest window turns if summary needs room
    adjusted_window = list(window_turns)
    while adjusted_window and (summary_tokens + window_tokens > available_budget):
        evicted = adjusted_window.pop(0)
        evicted_cost = count_message_tokens(
            "user", evicted.format_text(tool_override=capped_tools.get(evicted.index))
        )
        window_tokens -= evicted_cost

    # If budget is extremely tiny, drop the summary rather than overflowing
    if summary_tokens + window_tokens > available_budget:
        return None, adjusted_window, 0, window_tokens

    summary_msg = {"role": "system", "content": summary_content}
    return summary_msg, adjusted_window, summary_tokens, window_tokens


async def generate_rolling_summary(
    client: AsyncOpenAI,
    model: str,
    previous_summary: str,
    turns_to_condense: list[Turn],
) -> str:
    """
    Call OpenAI to fold newly dropped turns into the rolling summary.
    Called only every K turns (e.g., K=10) so downstream prompt prefixes stay
    cached on intermediate turns.
    """
    if not turns_to_condense:
        return previous_summary

    transcript = "\n\n".join(t.format_text() for t in turns_to_condense)
    prompt = (
        "Condense the incident-response conversation below into ONE concise paragraph "
        "(under 110 words). Describe the overall progression of troubleshooting, "
        "systems checked, and current status without listing noisy raw JSON fields.\n\n"
        f"Previous Summary:\n{previous_summary or 'None yet.'}\n\n"
        f"New Turns to Fold In:\n{transcript}"
    )

    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You summarize operational logs concisely."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=160,
    )
    return (response.choices[0].message.content or previous_summary).strip()