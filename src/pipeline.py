from src.config import (
    CAP_HEAD_TOKENS,
    CAP_TAIL_TOKENS,
    CAP_TRIGGER_TOKENS,
    MAX_RETRIEVED_TURN_TOKENS,
    RETRIEVE_BUDGET_TOKENS,
    RETRIEVE_TOP_K,
    SUMMARY_MAX_TOKENS,
)
from src.layers.cap import cap_turns
from src.layers.pin import build_pinned_messages
from src.layers.retrieve import find_at_risk_turns, retrieve_relevant_turns
from src.layers.summarize import attach_summary_with_backpressure
from src.layers.window import select_window_turns
from src.models import AssemblyResult, Turn
from src.tokens import count_message_tokens


def assemble_context(
    history: list[Turn],
    current_question: str,
    system_prompt: str,
    pinned_facts: list[str],
    budget_tokens: int,
    rolling_summary: str = "",
    enable_cap: bool = True,
    enable_pin: bool = True,
    enable_retrieve: bool = True,
    enable_window: bool = True,
    enable_summarize: bool = True,
    retrieve_budget: int = RETRIEVE_BUDGET_TOKENS,
    top_k: int = RETRIEVE_TOP_K,
) -> AssemblyResult:
    """
    Assemble the final OpenAI message array using the 5-stage context pipeline:
      1. CAP       -> shorten oversized tool outputs in place
      2. PIN       -> reserve space for system prompt + critical facts
      3. RETRIEVE  -> search turns that WINDOW will drop, append at suffix
      4. WINDOW    -> fill remaining budget with newest turns
      5. SUMMARIZE -> attach periodic summary of omitted history

    Prompt order:
      [system] -> [pinned] -> [summary] -> [window] -> [retrieved suffix] -> [question]
    """
    # --- Stage 1: CAP ---
    if enable_cap:
        capped_tools = cap_turns(
            turns=history,
            trigger_tokens=CAP_TRIGGER_TOKENS,
            head_tokens=CAP_HEAD_TOKENS,
            tail_tokens=CAP_TAIL_TOKENS,
        )
    else:
        capped_tools = {t.index: t.tool_output for t in history}

    # --- Stage 2: PIN ---
    active_facts = pinned_facts if enable_pin else []
    pin_messages, pin_tokens, pinned_preview = build_pinned_messages(
        system_prompt=system_prompt,
        pinned_facts=active_facts,
    )

    question_tokens = count_message_tokens("user", current_question)

    # Special Case: Raw Append-Only Baseline (when window & retrieve & summary are all off)
    if not enable_window and not enable_retrieve and not enable_summarize:
        raw_messages = list(pin_messages)
        history_tokens = 0
        for turn in history:
            rendered = turn.format_text(tool_override=capped_tools[turn.index])
            raw_messages.append({"role": "user", "content": rendered})
            history_tokens += count_message_tokens("user", rendered)
        raw_messages.append({"role": "user", "content": current_question})
        total = pin_tokens + history_tokens + question_tokens
        return AssemblyResult(
            messages=raw_messages,
            tokens_by_layer={
                "PIN": pin_tokens,
                "SUMMARY": 0,
                "WINDOW": history_tokens,
                "RETRIEVE": 0,
                "QUESTION": question_tokens,
            },
            total_prompt_tokens=total,
            budget_tokens=budget_tokens,
            within_budget=(total <= budget_tokens),
            window_turn_indices=[t.index for t in history],
            retrieved_turn_indices=[],
            dropped_turn_indices=[],
            debug_blocks={
                "Pinned": pinned_preview,
                "Summary": "Disabled (Raw Append-Only)",
                "Window": f"All {len(history)} raw turns included",
                "Retrieved Suffix": "Disabled",
            },
        )

    # Estimate summary space so lookahead knows how much room remains for WINDOW
    planned_summary_tokens = (
        count_message_tokens("system", f"Rolling Summary of Earlier History:\n{rolling_summary}")
        if (enable_summarize and rolling_summary.strip())
        else 0
    )

    # --- Stage 3: RETRIEVE (with Lookahead) ---
    suffix_msg = None
    retrieve_tokens = 0
    retrieved_indices: list[int] = []
    retrieve_preview = "Disabled"

    if enable_retrieve:
        estimated_window_space = max(
            budget_tokens - pin_tokens - planned_summary_tokens - question_tokens - retrieve_budget,
            0,
        )
        at_risk = find_at_risk_turns(
            turns=history,
            capped_tools=capped_tools,
            estimated_window_budget=estimated_window_space,
        )
        suffix_msg, retrieve_tokens, retrieved_indices, retrieve_preview = retrieve_relevant_turns(
            at_risk_turns=at_risk,
            question=current_question,
            retrieve_budget=retrieve_budget,
            top_k=top_k,
            max_turn_tokens=MAX_RETRIEVED_TURN_TOKENS,
        )

    # --- Stage 4: WINDOW ---
    window_turns = []
    if enable_window:
        remaining_for_window_and_summary = max(
            budget_tokens - pin_tokens - retrieve_tokens - question_tokens,
            0,
        )
        window_turns, _ = select_window_turns(
            turns=history,
            capped_tools=capped_tools,
            remaining_budget=remaining_for_window_and_summary,
        )

    # --- Stage 5: SUMMARIZE (with Eviction Back-Pressure) ---
    summary_msg = None
    summary_tokens = 0
    window_tokens = sum(
        count_message_tokens("user", t.format_text(tool_override=capped_tools[t.index]))
        for t in window_turns
    )
    summary_preview = "Disabled"

    if enable_summarize and rolling_summary.strip():
        available_for_summary_and_window = max(
            budget_tokens - pin_tokens - retrieve_tokens - question_tokens,
            0,
        )
        summary_msg, window_turns, summary_tokens, window_tokens = attach_summary_with_backpressure(
            summary_text=rolling_summary,
            window_turns=window_turns,
            capped_tools=capped_tools,
            available_budget=available_for_summary_and_window,
            max_summary_tokens=SUMMARY_MAX_TOKENS,
        )
        summary_preview = summary_msg["content"] if summary_msg else "Omitted due to tight budget."

    # --- Assemble Final Prompt in Prefix-Cache-Friendly Order ---
    final_messages: list[dict[str, str]] = list(pin_messages)

    if summary_msg:
        final_messages.append(summary_msg)

    window_texts: list[str] = []
    for turn in window_turns:
        rendered = turn.format_text(tool_override=capped_tools[turn.index])
        final_messages.append({"role": "user", "content": rendered})
        window_texts.append(rendered)

    if suffix_msg:
        final_messages.append(suffix_msg)

    final_messages.append({"role": "user", "content": current_question})

    window_indices = [t.index for t in window_turns]
    kept_set = set(window_indices) | set(retrieved_indices)
    dropped_indices = [t.index for t in history if t.index not in kept_set]

    total_tokens = (
        pin_tokens + summary_tokens + window_tokens + retrieve_tokens + question_tokens
    )

    return AssemblyResult(
        messages=final_messages,
        tokens_by_layer={
            "PIN": pin_tokens,
            "SUMMARY": summary_tokens,
            "WINDOW": window_tokens,
            "RETRIEVE": retrieve_tokens,
            "QUESTION": question_tokens,
        },
        total_prompt_tokens=total_tokens,
        budget_tokens=budget_tokens,
        within_budget=(total_tokens <= budget_tokens),
        window_turn_indices=window_indices,
        retrieved_turn_indices=retrieved_indices,
        dropped_turn_indices=dropped_indices,
        debug_blocks={
            "Pinned": pinned_preview,
            "Summary": summary_preview,
            "Window": "\n\n---\n\n".join(window_texts) if window_texts else "No recent turns fit.",
            "Retrieved Suffix": retrieve_preview,
        },
    )