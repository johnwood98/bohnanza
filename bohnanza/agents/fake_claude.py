"""Stand-ins for the Anthropic client, so tests and dry runs never call the real API.

- `ScriptedClient` returns replies you write in advance, for testing the decision loop.
- `RuleFollowingClient` reads the legal actions out of the prompt and picks one at random
  (sometimes chatting or updating notes), so whole games can run through the real agent
  code, prompts, traces and cost accounting for free.
"""

from __future__ import annotations

import contextlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeUsage:
    input_tokens: int = 500
    output_tokens: int = 100
    cache_read_input_tokens: int = 2300
    cache_creation_input_tokens: int = 0


@dataclass
class FakeBlock:
    type: str
    id: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    thinking: str = ""


@dataclass
class FakeResponse:
    content: list[FakeBlock]
    stop_reason: str = "tool_use"
    usage: FakeUsage = field(default_factory=FakeUsage)


_ids = iter(range(1, 10**9))


def tool(name: str, **inputs: Any) -> FakeBlock:
    return FakeBlock(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=inputs)


def submit(**action: Any) -> FakeBlock:
    return tool("submit_action", action=action)


def thinking(text: str) -> FakeBlock:
    return FakeBlock(type="thinking", thinking=text)


class _Messages:
    def __init__(self, owner: _FakeClient) -> None:
        self.owner = owner

    def create(self, **kwargs: Any) -> Any:
        self.owner.requests.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        return self.owner.reply(kwargs)


class _FakeClient:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.messages = _Messages(self)

    def reply(self, request: dict[str, Any]) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError


class ScriptedClient(_FakeClient):
    """Each entry is one reply: a list of blocks, a FakeResponse, or an exception to raise."""

    def __init__(self, replies: list[list[FakeBlock] | FakeResponse | Exception]) -> None:
        super().__init__()
        self.replies = list(replies)

    def reply(self, request: dict[str, Any]) -> Any:
        if not self.replies:
            raise AssertionError("ScriptedClient ran out of replies")
        nxt = self.replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt if isinstance(nxt, FakeResponse) else FakeResponse(content=nxt)


_LEGAL_LINE = re.compile(r"^- (\{.*\})$", re.MULTILINE)


def _texts(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content]
    out = []
    for part in content:
        if isinstance(part, dict):
            out.append(str(part.get("content") or part.get("text") or ""))
    return out


class RuleFollowingClient(_FakeClient):
    """Plays a legal action from the prompt every time, like a random agent."""

    def __init__(self, seed: int | str = 0, chat_rate: float = 0.05, notes_rate: float = 0.05):
        super().__init__()
        self.rng = random.Random(f"fake-claude:{seed}")
        self.chat_rate = chat_rate
        self.notes_rate = notes_rate

    def reply(self, request: dict[str, Any]) -> Any:
        legal: list[dict[str, Any]] = []
        for message in reversed(request["messages"]):
            if message["role"] != "user":
                continue
            for text in _texts(message["content"]):
                for line in _LEGAL_LINE.findall(text):
                    with contextlib.suppress(json.JSONDecodeError):  # skips "build your own"
                        legal.append(json.loads(line))
            if legal:
                break
        blocks = [thinking("Picking a legal action.")]
        if self.rng.random() < self.chat_rate:
            blocks.append(tool("send_message", to="all", text="Anyone want to trade?"))
        if self.rng.random() < self.notes_rate:
            blocks.append(tool("update_notes", notes=f"note {self.rng.randrange(1000)}"))
        if legal:
            blocks.append(submit(**self.rng.choice(legal)))
        return FakeResponse(content=blocks)
