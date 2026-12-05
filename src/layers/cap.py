from src.models import Turn
from src.tokens import ENCODING


def cap_tool_text(
    text: str,
    trigger_tokens: int = 65,
    head_tokens: int = 28,
    tail_tokens: int = 14,
) -> str:
    """
    If a tool output is longer than `trigger_tokens`, keep the beginning (head)
    and ending (tail) and replace the middle with an elision marker.
    No turns are dropped at this stage.
    """
    if not text:
        return ""

    tokens = ENCODING.encode(text)
    if len(tokens) <= trigger_tokens:
        return text

    head = ENCODING.decode(tokens[:head_tokens])
    tail = ENCODING.decode(tokens[-tail_tokens:])
    omitted_count = len(tokens) - head_tokens - tail_tokens
    return f"{head} ... [elided {omitted_count} tokens] ... {tail}"


def cap_turns(
    turns: list[Turn],
    trigger_tokens: int = 65,
    head_tokens: int = 28,
    tail_tokens: int = 14,
) -> dict[int, str]:
    """
    Return a dictionary mapping {turn.index: shortened_tool_output}.
    We keep the original Turn objects untouched so RETRIEVE can still search
    full uncapped text later.
    """
    capped_map: dict[int, str] = {}
    for turn in turns:
        capped_map[turn.index] = cap_tool_text(
            text=turn.tool_output,
            trigger_tokens=trigger_tokens,
            head_tokens=head_tokens,
            tail_tokens=tail_tokens,
        )
    return capped_map