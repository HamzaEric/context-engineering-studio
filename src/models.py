from dataclasses import dataclass, field


@dataclass
class Turn:
    """One conversational exchange: user message, assistant reply, and optional tool JSON."""
    index: int
    user: str
    assistant: str
    tool_output: str = ""

    def format_text(self, tool_override: str | None = None) -> str:
        """
        Render the turn as a clean text block with an explicit [turn N] tag.
        Explicit turn tags prevent the model from confusing historical tool logs
        with current system state.
        """
        tool_text = tool_override if tool_override is not None else self.tool_output
        lines = [
            f"[turn {self.index}]",
            f"User: {self.user}",
            f"Assistant: {self.assistant}",
        ]
        if tool_text:
            lines.append(f"Tool Output: {tool_text}")
        return "\n".join(lines)


@dataclass
class AssemblyResult:
    """The final OpenAI message list plus detailed diagnostics for the UI X-Ray."""
    messages: list[dict[str, str]]
    tokens_by_layer: dict[str, int]
    total_prompt_tokens: int
    budget_tokens: int
    within_budget: bool
    window_turn_indices: list[int] = field(default_factory=list)
    retrieved_turn_indices: list[int] = field(default_factory=list)
    dropped_turn_indices: list[int] = field(default_factory=list)
    debug_blocks: dict[str, str] = field(default_factory=dict)

def turns_from_dicts(raw_turns: list[dict]) -> list[Turn]:
    return [
        Turn(
            index=item["index"],
            user=item["user"],
            assistant=item["assistant"],
            tool_output=item.get("tool_output", ""),
        )
        for item in raw_turns
    ]