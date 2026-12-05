import tiktoken

# o200k_base is the encoding used by GPT-4o / GPT-4.1 / GPT-5 series models
ENCODING = tiktoken.get_encoding("o200k_base")


def count_text_tokens(text: str) -> int:
    """Return the exact number of tokens in a plain string."""
    if not text:
        return 0
    return len(ENCODING.encode(text))


def count_message_tokens(role: str, content: str) -> int:
    """Return token count for one chat message including OpenAI's 4-token framing overhead."""
    return count_text_tokens(role) + count_text_tokens(content) + 4


def slice_tokens(text: str, max_tokens: int) -> str:
    """Safely trim a string down to at most `max_tokens` tokens."""
    if max_tokens <= 0 or not text:
        return ""
    tokens = ENCODING.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return ENCODING.decode(tokens[:max_tokens])