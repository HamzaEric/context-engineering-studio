from src.models import Turn, turns_from_dicts
from src.llm_client import run_chat_completion
from src.models import Turn
from src.pipeline import assemble_context

# The 6 ablation configurations from the research paper
ABLATION_CONFIGS = [
    {
        "name": "1. Raw Append-Only",
        "cap": False, "pin": False, "retrieve": False, "window": False, "summarize": False,
    },
    {
        "name": "2. Sliding Window Only",
        "cap": False, "pin": False, "retrieve": False, "window": True, "summarize": False,
    },
    {
        "name": "3. Cap + Window",
        "cap": True, "pin": False, "retrieve": False, "window": True, "summarize": False,
    },
    {
        "name": "4. Cap + Pin + Window",
        "cap": True, "pin": True, "retrieve": False, "window": True, "summarize": False,
    },
    {
        "name": "5. Cap + Pin + Retrieve + Window",
        "cap": True, "pin": True, "retrieve": True, "window": True, "summarize": False,
    },
    {
        "name": "6. Full 5-Stage Pipeline",
        "cap": True, "pin": True, "retrieve": True, "window": True, "summarize": True,
    },
]

STATIC_INCIDENT_SUMMARY = (
    "Ops-desk and SRE teams rotated through SEV2-9041 troubleshooting across primary and failover "
    "regions, isolating Postgres lock contention, Redis memory pressure, Kafka consumer lag, and "
    "dead-letter queue buildup while applying batch throttling and index repairs."
)


def check_fact_present(messages: list[dict[str, str]], expected_answer: str) -> bool:
    """Deterministic Gate 1: Is the ground-truth identifier physically inside the assembled prompt?"""
    needle = expected_answer.lower()
    full_prompt_text = "\n".join(m["content"] for m in messages).lower()
    return needle in full_prompt_text


def check_fact_recalled(model_answer: str, expected_answer: str) -> bool:
    """Deterministic Gate 2: Did the LLM actually output the ground-truth identifier?"""
    return expected_answer.lower() in model_answer.lower()


def run_offline_ablation(
    turns: list[Turn],
    probes: list[dict],
    system_prompt: str,
    pinned_facts: list[str],
    budget_tokens: int,
) -> list[dict]:
    """
    Zero-API-cost evaluation across all 6 configurations and all 31 planted facts.
    Measures:
      - Within Budget % (would the provider accept the request?)
      - Fact Present %  (did the assembler keep the needle inside the prompt?)
      - Avg Prompt Tokens
    """
    results = []

    for cfg in ABLATION_CONFIGS:
        accepted_count = 0
        fact_present_count = 0
        total_tokens_sum = 0

        for probe in probes:
            history_slice = [t for t in turns if t.index <= probe["probe_turn"]]
            assembly = assemble_context(
                history=history_slice,
                current_question=probe["question"],
                system_prompt=system_prompt,
                pinned_facts=pinned_facts,
                budget_tokens=budget_tokens,
                rolling_summary=STATIC_INCIDENT_SUMMARY if cfg["summarize"] else "",
                enable_cap=cfg["cap"],
                enable_pin=cfg["pin"],
                enable_retrieve=cfg["retrieve"],
                enable_window=cfg["window"],
                enable_summarize=cfg["summarize"],
            )
            total_tokens_sum += assembly.total_prompt_tokens
            if assembly.within_budget:
                accepted_count += 1
                if check_fact_present(assembly.messages, probe["expected_answer"]):
                    fact_present_count += 1

        n = max(len(probes), 1)
        results.append(
            {
                "Configuration": cfg["name"],
                "Within Budget (%)": round((accepted_count / n) * 100, 1),
                "Fact Present (%)": round((fact_present_count / n) * 100, 1),
                "Avg Prompt Tokens": int(total_tokens_sum / n),
                "Budget Ceiling": budget_tokens,
            }
        )

    return results


async def run_live_single_probe(
    turns: list[Turn],
    probe: dict,
    system_prompt: str,
    pinned_facts: list[str],
    budget_tokens: int,
    model: str,
) -> list[dict]:
    """
    Run one probe (e.g., Turn 95 asking about Turn 82's 'shard-19') across all
    6 configurations against OpenAI to compare acceptance, fact_present, and fact_recalled.
    """
    rows = []
    history_slice = [t for t in turns if t.index <= probe["probe_turn"]]

    for cfg in ABLATION_CONFIGS:
        assembly = assemble_context(
            history=history_slice,
            current_question=probe["question"],
            system_prompt=system_prompt,
            pinned_facts=pinned_facts,
            budget_tokens=budget_tokens,
            rolling_summary=STATIC_INCIDENT_SUMMARY if cfg["summarize"] else "",
            enable_cap=cfg["cap"],
            enable_pin=cfg["pin"],
            enable_retrieve=cfg["retrieve"],
            enable_window=cfg["window"],
            enable_summarize=cfg["summarize"],
        )

        present = check_fact_present(assembly.messages, probe["expected_answer"])

        if not assembly.within_budget:
            rows.append(
                {
                    "Configuration": cfg["name"],
                    "Status": f"REJECTED ({assembly.total_prompt_tokens:,} > {budget_tokens:,})",
                    "Fact Present": present,
                    "Fact Recalled": False,
                    "Cached Tokens": 0,
                    "Model Answer": "Request blocked before API call (exceeds token ceiling).",
                }
            )
            continue

        llm_out = await run_chat_completion(messages=assembly.messages, model=model)
        recalled = check_fact_recalled(llm_out["answer"], probe["expected_answer"])

        rows.append(
            {
                "Configuration": cfg["name"],
                "Status": f"OK ({llm_out['prompt_tokens']:,} tok)",
                "Fact Present": present,
                "Fact Recalled": recalled,
                "Cached Tokens": llm_out["cached_tokens"],
                "Model Answer": llm_out["answer"],
            }
        )

    return rows