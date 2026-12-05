import asyncio
import pandas as pd
import plotly.express as px
import streamlit as st
from openai import AuthenticationError

from data.incident_generator import load_incident_dataset
from src.config import (
    AI_KEY,
    AI_MODEL,
    DEFAULT_PROMPT_BUDGET,
    SUMMARY_INTERVAL_K,
)
from src.harness import (
    STATIC_INCIDENT_SUMMARY,
    run_live_single_probe,
    run_offline_ablation,
)
from src.layers.summarize import generate_rolling_summary
from src.llm_client import get_openai_client, run_chat_completion
from src.models import Turn, turns_from_dicts
from src.pipeline import assemble_context
from store.db import (
    append_turn,
    get_summary_state,
    init_db,
    load_session_turns,
    log_telemetry,
    replace_session_turns,
    save_summary_state,
)

st.set_page_config(
    page_title="Context Engineering Studio",
    page_icon="🧠",
    layout="wide",
)

init_db()
DATASET = load_incident_dataset()
SESSION_ID = "default_incident_session"

# Seed SQLite with the first 94 turns of the incident scenario on first boot
if not load_session_turns(SESSION_ID):
    initial_turns = turns_from_dicts(DATASET["turns"][:94])
    replace_session_turns(SESSION_ID, initial_turns, summary_text=STATIC_INCIDENT_SUMMARY)

# --- Sidebar: Live Pipeline Controls (No secrets passed to UI) ---
with st.sidebar:
    st.title("Context Layer Controls")
    st.caption(f"Model: `{AI_MODEL}`")

    if AI_KEY:
        st.caption("API status: Configured via server environment")
    else:
        st.warning("Set `AI_KEY` in `.env` (or Streamlit Secrets) to enable live OpenAI calls.")

    budget_tokens = st.slider(
        "Prompt Token Budget (B)",
        min_value=800,
        max_value=8000,
        value=DEFAULT_PROMPT_BUDGET,
        step=100,
        help="Simulates the provider tokens-per-minute ceiling minus completion reserve.",
    )

    summary_k = st.slider(
        "Summary Refresh Cadence (every K turns)",
        min_value=3,
        max_value=20,
        value=SUMMARY_INTERVAL_K,
        help="Refreshing every K turns keeps the prompt prefix stable for OpenAI caching.",
    )

    st.subheader("Toggle Pipeline Layers")
    use_cap = st.checkbox("1. CAP (Elide long tool outputs)", value=True)
    use_pin = st.checkbox("2. PIN (System + critical facts)", value=True)
    use_retrieve = st.checkbox("3. RETRIEVE (BM25 suffix block)", value=True)
    use_window = st.checkbox("4. WINDOW (Recent turns)", value=True)
    use_summarize = st.checkbox("5. SUMMARIZE (Rolling K-turn summary)", value=True)

    st.divider()
    if st.button("Reset to 94-Turn Incident State", use_container_width=True):
        reset_turns = turns_from_dicts(DATASET["turns"][:94])
        replace_session_turns(SESSION_ID, reset_turns, summary_text=STATIC_INCIDENT_SUMMARY)
        st.session_state.pop("last_assembly", None)
        st.session_state.pop("last_llm_result", None)
        st.session_state.pop("last_question", None)
        st.rerun()

st.header("Context Engineering Layer for Long-Horizon Agents")
st.caption("5-Stage Prompt Assembler: CAP → PIN → RETRIEVE → WINDOW → SUMMARIZE")

tab_live, tab_ablation = st.tabs([
    "1. Live Agent & Context X-Ray",
    "2. 6-Configuration Ablation Lab",
])

# ==============================================================================
# TAB 1: CLEAN SINGLE-COLUMN FLOW (ANSWER FIRST, X-RAY BELOW)
# ==============================================================================
with tab_live:
    turns = load_session_turns(SESSION_ID)
    summary_text, last_sum_turn = get_summary_state(SESSION_ID)

    st.subheader(f"Conversation History ({len(turns)} turns stored)")
    st.info(
        "Turn 82's tool output contains `\"blame_partition\": \"shard-19\"`. "
        "At Turn 95, that turn has scrolled past the recent window—test whether "
        "the 5-stage pipeline recovers it under your token budget."
    )

    preset_clicked = st.button(
        "Ask Turn-95 Probe: 'Which partition ended up carrying the blame?'",
        type="primary",
        use_container_width=True,
    )

    with st.expander("View Recent Stored Turns (Last 5)", expanded=False):
        for t in turns[-5:]:
            st.markdown(f"**Turn {t.index}** — {t.assistant}")
            if t.tool_output:
                st.code(t.tool_output, language="json")

    user_question = st.chat_input("Ask any question about the incident (or test Turn 95)...")
    active_question = (
        "Which partition ended up carrying the blame?"
        if preset_clicked
        else user_question
    )

    if active_question:
        assembly = assemble_context(
            history=turns,
            current_question=active_question,
            system_prompt=DATASET["system_prompt"],
            pinned_facts=DATASET["pinned_facts"],
            budget_tokens=budget_tokens,
            rolling_summary=summary_text,
            enable_cap=use_cap,
            enable_pin=use_pin,
            enable_retrieve=use_retrieve,
            enable_window=use_window,
            enable_summarize=use_summarize,
        )
        st.session_state["last_assembly"] = assembly
        st.session_state["last_question"] = active_question

        if not assembly.within_budget:
            st.session_state.pop("last_llm_result", None)
            st.error(
                f"Request Rejected by Budget Gate: assembled {assembly.total_prompt_tokens:,} "
                f"tokens, exceeding your {budget_tokens:,}-token ceiling. "
                "Enable CAP + WINDOW or raise the budget slider."
            )
        elif not AI_KEY:
            st.session_state.pop("last_llm_result", None)
            st.warning("Prompt assembled locally (inspect the X-Ray below), but `AI_KEY` is not set.")
        else:
            try:
                with st.spinner("Calling OpenAI with assembled context..."):
                    llm_result = asyncio.run(
                        run_chat_completion(
                            messages=assembly.messages,
                            model=AI_MODEL,
                        )
                    )
                st.session_state["last_llm_result"] = llm_result

                next_idx = (turns[-1].index + 1) if turns else 1
                new_turn = Turn(
                    index=next_idx,
                    user=active_question,
                    assistant=llm_result["answer"],
                )
                append_turn(SESSION_ID, new_turn)
                log_telemetry(
                    session_id=SESSION_ID,
                    turn_index=next_idx,
                    prompt_tokens=llm_result["prompt_tokens"],
                    cached_tokens=llm_result["cached_tokens"],
                    completion_tokens=llm_result["completion_tokens"],
                )

                if use_summarize and (next_idx - last_sum_turn) >= summary_k:
                    updated_turns = load_session_turns(SESSION_ID)
                    turns_to_fold = [
                        t for t in updated_turns if last_sum_turn < t.index <= next_idx - 4
                    ]
                    if turns_to_fold:
                        new_summary = asyncio.run(
                            generate_rolling_summary(
                                client=get_openai_client(),
                                model=AI_MODEL,
                                previous_summary=summary_text,
                                turns_to_condense=turns_to_fold,
                            )
                        )
                        save_summary_state(SESSION_ID, new_summary, next_idx - 4)

            except AuthenticationError:
                st.session_state.pop("last_llm_result", None)
                st.error(
                    "Authentication failed (401): OpenAI rejected the server-side `AI_KEY`. "
                    "Verify the key in `.env` (or Streamlit Secrets) and restart the app."
                )

    if "last_llm_result" in st.session_state:
        res = st.session_state["last_llm_result"]
        with st.container(border=True):
            st.markdown(f"**Question:** {st.session_state.get('last_question', '')}")
            st.markdown(f"**Assistant:** {res['answer']}")

    if "last_assembly" in st.session_state:
        assembly = st.session_state["last_assembly"]
        llm_res = st.session_state.get("last_llm_result")

        st.divider()
        st.subheader("Context Assembly X-Ray")

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Assembled Tokens",
            f"{assembly.total_prompt_tokens:,} / {budget_tokens:,}",
            delta="Within Budget" if assembly.within_budget else "Over Budget",
            delta_color="normal" if assembly.within_budget else "inverse",
        )
        m2.metric(
            "Retrieved Turns",
            str(assembly.retrieved_turn_indices or "None"),
            help="Older turns recovered by BM25 and appended as a cache-safe suffix.",
        )
        m3.metric(
            "OpenAI Cached Tokens",
            f"{llm_res['cached_tokens']:,}" if llm_res else "—",
            delta=f"{llm_res['cache_hit_pct']}% cache hit" if llm_res else "Not sent to API",
        )

        layer_df = pd.DataFrame(
            [
                {"Stage": stage, "Tokens": tok, "Prompt": "Assembled Prompt"}
                for stage, tok in assembly.tokens_by_layer.items()
            ]
        )
        fig_budget = px.bar(
            layer_df,
            x="Tokens",
            y="Prompt",
            color="Stage",
            orientation="h",
            title="Token Allocation Across Pipeline Stages (Prefix → Suffix Order)",
            color_discrete_map={
                "PIN": "#0052FF",
                "SUMMARY": "#8B5CF6",
                "WINDOW": "#05B169",
                "RETRIEVE": "#F59E0B",
                "QUESTION": "#64748B",
            },
        )
        fig_budget.add_vline(x=budget_tokens, line_dash="dash", line_color="#EF4444")
        fig_budget.update_layout(
            height=220,
            margin=dict(l=10, r=10, t=55, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_budget, use_container_width=True)

        b_ret, b_pin, b_sum, b_win = st.tabs([
            "Retrieved Suffix (BM25)",
            "Pinned Facts",
            "Rolling Summary",
            "Recent Window Turns",
        ])
        with b_ret:
            st.code(assembly.debug_blocks.get("Retrieved Suffix", ""), language="text")
        with b_pin:
            st.code(assembly.debug_blocks.get("Pinned", ""), language="text")
        with b_sum:
            st.code(assembly.debug_blocks.get("Summary", ""), language="text")
        with b_win:
            st.code(assembly.debug_blocks.get("Window", ""), language="text")

# ==============================================================================
# TAB 2: 6-CONFIGURATION ABLATION LAB
# ==============================================================================
with tab_ablation:
    st.subheader("6-Configuration Ablation Ladder (31 Planted Facts)")
    st.write(
        "Compare all six architectures from the research paper under your current "
        f"**{budget_tokens:,}-token** ceiling to separate request acceptance from factual recall."
    )

    all_turns = turns_from_dicts(DATASET["turns"])
    probes = DATASET["probes"]

    col_btn1, col_btn2 = st.columns(2)
    run_offline_clicked = col_btn1.button(
        "Run Zero-Cost Offline Benchmark (All 31 Facts)",
        type="primary",
        use_container_width=True,
    )
    run_live_clicked = col_btn2.button(
        "Run Live OpenAI Comparison on Turn-95 Probe ('shard-19')",
        use_container_width=True,
        disabled=(not AI_KEY),
    )

    if run_offline_clicked:
        offline_rows = run_offline_ablation(
            turns=all_turns,
            probes=probes,
            system_prompt=DATASET["system_prompt"],
            pinned_facts=DATASET["pinned_facts"],
            budget_tokens=budget_tokens,
        )
        st.session_state["offline_results"] = offline_rows

    if "offline_results" in st.session_state:
        df_off = pd.DataFrame(st.session_state["offline_results"])
        st.dataframe(df_off, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_recall = px.bar(
                df_off,
                x="Configuration",
                y=["Within Budget (%)", "Fact Present (%)"],
                barmode="group",
                title="Request Acceptance vs. Ground-Truth Fact Survival (%)",
            )
            fig_recall.update_layout(height=360)
            st.plotly_chart(fig_recall, use_container_width=True)
        with c2:
            fig_tok = px.bar(
                df_off,
                x="Configuration",
                y="Avg Prompt Tokens",
                title="Average Prompt Size vs. Token Budget Ceiling",
            )
            fig_tok.add_hline(y=budget_tokens, line_dash="dash", line_color="#EF4444")
            fig_tok.update_layout(height=360)
            st.plotly_chart(fig_tok, use_container_width=True)

    if run_live_clicked:
        turn_95_probe = probes[0]
        try:
            with st.spinner("Testing all 6 configurations against OpenAI..."):
                live_rows = asyncio.run(
                    run_live_single_probe(
                        turns=all_turns,
                        probe=turn_95_probe,
                        system_prompt=DATASET["system_prompt"],
                        pinned_facts=DATASET["pinned_facts"],
                        budget_tokens=budget_tokens,
                        model=AI_MODEL,
                    )
                )
            st.session_state["live_probe_results"] = live_rows
        except AuthenticationError:
            st.error("Authentication failed (401): Check your API key in `.env` or Streamlit Secrets.")

    if "live_probe_results" in st.session_state:
        st.markdown("#### Live OpenAI Grading Results (`shard-19` at Turn 95)")
        st.dataframe(
            pd.DataFrame(st.session_state["live_probe_results"]),
            use_container_width=True,
            hide_index=True,
        )