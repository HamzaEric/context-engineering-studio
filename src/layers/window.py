from src.models import Turn
from src.tokens import count_message_tokens


def select_window_turns(
    turns: list[Turn],
    capped_tools: dict[int, str],
    remaining_budget: int,
) -> tuple[list[Turn], int]:
    """
    Walk backward from the newest turn and pack as many capped turns as fit
    within `remaining_budget`. Return them in chronological order.
    """
    if remaining_budget <= 0 or not turns:
        return [], 0

    chosen_reversed: list[Turn] = []
    used_tokens = 0

    for turn in reversed(turns):
        rendered = turn.format_text(tool_override=capped_tools.get(turn.index))
        cost = count_message_tokens("user", rendered)
        if used_tokens + cost > remaining_budget:
            break
        chosen_reversed.append(turn)
        used_tokens += cost

    chosen_reversed.reverse()
    return chosen_reversed, used_tokens