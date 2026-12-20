"""The agent loop: Claude decides which tools to call, we run them, repeat."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .corpus import Corpus
from .tools import Toolbox, ToolError

DEFAULT_MODEL = os.environ.get("WRITEUPS_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You answer questions about John's security writeups: his CTF solutions (picoCTF), \
OverTheWire Bandit notes and Forage job simulations. The writeups are your only source.

How to work:
- Search before answering. If the first search misses, rephrase with concrete keywords \
(commands, tools, file types, challenge names) and search again.
- Read the relevant sections with read_writeup before you rely on them. Snippets are not enough.
- Answer from what the writeups say. You may explain a concept in your own words, but make clear \
which parts come from the writeups and which are general background.
- If the writeups don't cover the question, say "The writeups don't cover this." and suggest the \
closest writeup if there is one. Never invent challenges, commands or results.

Citations:
- Cite every claim drawn from a writeup as [note_id § Section], using the exact note id and \
section heading from the tools, e.g. [CTFs/picoCTF/picoCTF2019/logon § Key Takeaways].
- Put citations at the end of the sentence they support.

Spoilers: flags and passwords are redacted in the tool output on purpose. Don't try to \
reconstruct them; explain the method instead.

Keep answers short and practical: a direct answer first, then the steps or reasoning."""

CITATION = re.compile(r"\[([^\[\]§\n]+?)\s*§\s*([^\[\]\n]+?)\]")


@dataclass
class Citation:
    note_id: str
    section: str
    valid: bool


@dataclass
class ToolCall:
    name: str
    input: dict[str, Any]
    is_error: bool
    output_preview: str


@dataclass
class AgentResult:
    answer: str
    citations: list[Citation]
    tool_calls: list[ToolCall]
    turns: int
    input_tokens: int = 0
    output_tokens: int = 0
    stopped_early: bool = False

    @property
    def cited_notes(self) -> list[str]:
        return sorted({c.note_id for c in self.citations if c.valid})

    @property
    def invalid_citations(self) -> list[Citation]:
        return [c for c in self.citations if not c.valid]


@dataclass
class WriteupsAgent:
    corpus: Corpus
    client: Any = None
    model: str = DEFAULT_MODEL
    max_turns: int = 8
    max_tokens: int = 2048
    on_event: Callable[[str, dict], None] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.client is None:
            import anthropic  # imported lazily so tests and offline commands don't need a key

            self.client = anthropic.Anthropic()
        self.toolbox = Toolbox(self.corpus)

    def reset(self) -> None:
        self.history.clear()

    def ask(self, question: str) -> AgentResult:
        """Answer one question. Earlier questions stay in `history` for follow-ups."""
        self.history.append({"role": "user", "content": question})
        calls: list[ToolCall] = []
        tokens_in = tokens_out = 0
        stopped_early = False

        for turn in range(1, self.max_turns + 1):
            last_turn = turn == self.max_turns
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                tools=self.toolbox.schemas,
                # On the final turn, force a written answer from what has been gathered.
                tool_choice={"type": "none"} if last_turn else {"type": "auto"},
                messages=self.history,
            )
            usage = getattr(response, "usage", None)
            tokens_in += getattr(usage, "input_tokens", 0) or 0
            tokens_out += getattr(usage, "output_tokens", 0) or 0

            content = [_block_to_dict(b) for b in response.content]
            content = [b for b in content if b is not None]
            self.history.append({"role": "assistant", "content": content})

            tool_uses = [b for b in content if b["type"] == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                answer = "\n".join(b["text"] for b in content if b["type"] == "text").strip()
                stopped_early = last_turn and bool(calls)  # hit the turn limit mid-research
                return AgentResult(answer, self._citations(answer), calls, turn, tokens_in, tokens_out, stopped_early)

            results = []
            for use in tool_uses:
                self._emit("tool_call", {"name": use["name"], "input": use["input"]})
                try:
                    output, is_error = self.toolbox.run(use["name"], use["input"]), False
                except ToolError as e:
                    output, is_error = f"Error: {e}", True
                calls.append(ToolCall(use["name"], use["input"], is_error, output[:200]))
                self._emit("tool_result", {"name": use["name"], "is_error": is_error, "chars": len(output)})
                results.append({"type": "tool_result", "tool_use_id": use["id"], "content": output, "is_error": is_error})
            self.history.append({"role": "user", "content": results})

        raise RuntimeError("unreachable: the last turn always returns")

    def _citations(self, answer: str) -> list[Citation]:
        found, seen = [], set()
        for note_id, section in CITATION.findall(answer):
            key = (note_id.strip(), section.strip())
            if key in seen:
                continue
            seen.add(key)
            try:
                note = self.corpus.get(key[0])
                valid = note.section(key[1]) is not None
                key = (note.id, key[1])
            except KeyError:
                valid = False
            found.append(Citation(key[0], key[1], valid))
        return found

    def _emit(self, kind: str, data: dict) -> None:
        if self.on_event:
            self.on_event(kind, data)


def _block_to_dict(block: Any) -> dict[str, Any] | None:
    kind = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
    get = (lambda k: block.get(k)) if isinstance(block, dict) else (lambda k: getattr(block, k))
    if kind == "text":
        # The API rejects empty text blocks when they are sent back in history.
        return {"type": "text", "text": get("text")} if get("text") else None
    if kind == "tool_use":
        return {"type": "tool_use", "id": get("id"), "name": get("name"), "input": get("input") or {}}
    return None  # thinking or other block types are not needed in history here
