from openai import AsyncOpenAI
from src.config import AI_KEY, AI_MODEL, AI_URL, MAX_COMPLETION_TOKENS, TEMPERATURE


def get_openai_client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=AI_KEY, base_url=AI_URL)


async def run_chat_completion(
    messages: list[dict[str, str]],
    model: str = AI_MODEL,
    max_tokens: int = MAX_COMPLETION_TOKENS,
) -> dict:
    """
    Send assembled prompt to OpenAI and extract answer + prefix-cache telemetry.
    """
    client = get_openai_client()
    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=max_tokens,
    )

    answer = (response.choices[0].message.content or "").strip()
    usage = response.usage
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0

    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", 0) or 0
    cache_hit_pct = round((cached_tokens / prompt_tokens) * 100, 1) if prompt_tokens > 0 else 0.0

    return {
        "answer": answer,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "cache_hit_pct": cache_hit_pct,
    }