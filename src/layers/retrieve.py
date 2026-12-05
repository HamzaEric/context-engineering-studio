import re
from rank_bm25 import BM25Okapi
from src.models import Turn
from src.tokens import count_message_tokens, slice_tokens


def _tokenize_words(text: str) -> list[str]:
    """Split text into lowercase keywords while keeping IDs like 'shard-19' intact."""
    return re.findall(r"[a-z0-9_-]+", text.lower())


def find_at_risk_turns(
    turns: list[Turn],
    capped_tools: dict[int, str],
    estimated_window_budget: int,
) -> list[Turn]:
    """
    Lookahead helper: simulate walking backward from the newest turn to see
    which older turns will NOT fit into the recent window.
    BM25 will only search those older 'at-risk' turns so we never duplicate
    turns already in the recent window.
    """
    if estimated_window_budget <= 0:
        return list(turns)

    used_tokens = 0
    cutoff_index = len(turns)

    for i in range(len(turns) - 1, -1, -1):
        turn = turns[i]
        rendered = turn.format_text(tool_override=capped_tools.get(turn.index))
        cost = count_message_tokens("user", rendered)
        if used_tokens + cost > estimated_window_budget:
            break
        used_tokens += cost
        cutoff_index = i

    return turns[:cutoff_index]


def retrieve_relevant_turns(
    at_risk_turns: list[Turn],
    question: str,
    retrieve_budget: int = 480,
    top_k: int = 2,
    max_turn_tokens: int = 240,
) -> tuple[dict[str, str] | None, int, list[int], str]:
    """
    Search older turns (using their UNCAPPED originals so elided JSON fields
    can still be found), cap each selected turn to `max_turn_tokens`, and return
    a single suffix block to append right before the user's question.
    """
    if not at_risk_turns or retrieve_budget <= 0:
        return None, 0, [], "No older turns needed retrieval."

    query_words = _tokenize_words(question)
    if not query_words:
        return None, 0, [], "Empty query."

    # Build BM25 index over full uncapped text of at-risk turns
    corpus = [_tokenize_words(t.format_text()) for t in at_risk_turns]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_words)

    # Pair each turn with its BM25 score and sort highest first
    scored_turns = sorted(
        zip(scores, at_risk_turns),
        key=lambda item: item[0],
        reverse=True,
    )

    selected_blocks: list[str] = []
    selected_indices: list[int] = []
    used_tokens = 0

    for score, turn in scored_turns[:top_k]:
        if score <= 0:
            continue

        # Recover uncapped turn, but cap it to `max_turn_tokens` so one giant
        # JSON payload cannot overflow the retrieval budget
        raw_text = turn.format_text()
        safe_text = slice_tokens(raw_text, max_turn_tokens)
        block_cost = count_message_tokens("user", safe_text)

        if used_tokens + block_cost <= retrieve_budget:
            selected_blocks.append(safe_text)
            selected_indices.append(turn.index)
            used_tokens += block_cost

    if not selected_blocks:
        return None, 0, [], "No matching older turns found above score threshold."

    joined = "\n\n---\n\n".join(selected_blocks)
    suffix_content = (
        "Retrieved Historical Turns (Matched by Keyword Relevance):\n"
        f"{joined}"
    )
    exact_cost = count_message_tokens("user", suffix_content)
    suffix_msg = {"role": "user", "content": suffix_content}

    return suffix_msg, exact_cost, sorted(selected_indices), suffix_content