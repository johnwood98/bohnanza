"""The Claude agent: plays one seat through the Messages API with a manual tool loop.

One *decision* (the runner asking this seat for an action) is a fresh mini-conversation:
the cached system prompt and tools, then one user message rendered by `claude_prompts`.
Claude replies with tool calls; chat, notes and thinking are handled first and the
`submit_action` call becomes the action returned to the runner. If the engine rejects
it, the runner calls `on_result` and then `act` again, and the rejection goes back into
the same conversation as the tool result, so Claude retries with its reasoning intact.
Once an action is accepted, everything but the notes is forgotten.

Every API call produces a `CallRecord` (tokens, cost, latency, what Claude did), which
the runner can write to the agent trace.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ValidationError

from bohnanza.agents.base import OutgoingMessage
from bohnanza.agents.claude_prompts import (
    NOTES_LIMIT,
    build_system_prompt,
    render_decision,
    render_legal,
)
from bohnanza.api.session import ChatMessageView, Observation
from bohnanza.engine.actions import (
    ACTION_ADAPTER,
    Accepted,
    Action,
    LegalActions,
    Pass,
    Rejection,
    action_to_json,
)
from bohnanza.engine.config import GameConfig

DEFAULT_MODEL = "claude-haiku-5-5"


# -------------------------------------------------------------------- prices


class Prices(BaseModel):
    """US dollars per million tokens."""

    input: float
    cache_write: float  # 5-minute cache writes (1.25x input)
    cache_read: float
    output: float


PRICES_AS_OF = "2026-12-10"
PRICES: dict[str, Prices] = {
    "claude-haiku-5-5": Prices(input=0.10, cache_write=0.125, cache_read=0.01, output=0.50),
}


def cost_usd(model: str, usage: dict[str, Any]) -> float | None:
    """Cost of one call from its usage numbers, or None for a model not in the table."""
    p = PRICES.get(model)
    if p is None:
        return None
    total = (
        (usage.get("input_tokens") or 0) * p.input
        + (usage.get("cache_creation_input_tokens") or 0) * p.cache_write
        + (usage.get("cache_read_input_tokens") or 0) * p.cache_read
        + (usage.get("output_tokens") or 0) * p.output
    )
    return total / 1_000_000


# --------------------------------------------------------------------- tools


def _strictify(node: Any) -> Any:
    """Adapt Pydantic's JSON schema to what strict tool use accepts: anyOf instead of
    oneOf, no discriminator or titles, and additionalProperties false on every object."""
    if isinstance(node, list):
        return [_strictify(n) for n in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in ("discriminator", "title", "description"):
            continue
        out["anyOf" if key == "oneOf" else key] = _strictify(value)
    if out.get("type") == "object":
        out["additionalProperties"] = False
        # Make the "type"/"kind" tags required so every action names what it is.
        tags = [
            k for k, v in out.get("properties", {}).items() if isinstance(v, dict) and "const" in v
        ]
        if tags:
            out["required"] = sorted(set(out.get("required", [])) | set(tags))
    return out


def action_schema() -> dict[str, Any]:
    raw = _strictify(ACTION_ADAPTER.json_schema())
    defs = raw.pop("$defs", {})
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"action": raw},
        "required": ["action"],
        "additionalProperties": False,
    }
    if defs:
        schema["$defs"] = defs
    return schema


def build_tools(think_tool: bool = True, strict: bool = True) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "name": "submit_action",
            "description": (
                "Submit your game move. Call it exactly once in every reply. Pick from the "
                "legal actions you were shown, or build an offer. If the harness rejects "
                "the action, the result says why and you can try again."
            ),
            "input_schema": action_schema(),
        },
        {
            "name": "send_message",
            "description": (
                'Send a chat message to one player (their seat number) or to "all". Other '
                "players read it after you submit your action. Chat is never binding."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": 'A seat number such as "2", or "all".',
                    },
                    "text": {"type": "string"},
                },
                "required": ["to", "text"],
                "additionalProperties": False,
            },
        },
        {
            "name": "update_notes",
            "description": (
                f"Replace your private notes (at most {NOTES_LIMIT} characters). They are "
                "your only memory between decisions."
            ),
            "input_schema": {
                "type": "object",
                "properties": {"notes": {"type": "string"}},
                "required": ["notes"],
                "additionalProperties": False,
            },
        },
    ]
    if think_tool:
        tools.append(
            {
                "name": "think",
                "description": "A private scratchpad for your reasoning. Nobody else sees it.",
                "input_schema": {
                    "type": "object",
                    "properties": {"thought": {"type": "string"}},
                    "required": ["thought"],
                    "additionalProperties": False,
                },
            }
        )
    if strict:
        for tool in tools:
            tool["strict"] = True
    return tools


# ------------------------------------------------------------------- records


class CallRecord(BaseModel):
    """One API call, as written to the agent trace."""

    seat: int
    decision: int  # this agent's decision number, from 1
    call: int  # API call number within the decision, from 1
    seq: int  # last event seq the agent had seen
    model: str
    sent: list[str]  # what this call added to the conversation (decision message or results)
    tool_calls: list[dict[str, Any]]
    thinking: list[str]  # summarized native thinking
    text: list[str]
    stop_reason: str | None
    usage: dict[str, Any]
    cost_usd: float | None
    latency_ms: float
    outcome: Literal["action", "no_action", "api_error"]
    error: str | None = None


class Fallback(BaseModel):
    seat: int
    decision: int
    reason: Literal["api_error", "call_cap"]
    action: dict[str, Any]


class BudgetExceeded(Exception):
    """A game reached its spending cap. The runner stops the game and marks it invalid."""


class GameBudget:
    """Spending cap shared by every Claude seat in one game."""

    def __init__(self, limit_usd: float) -> None:
        self.limit_usd = limit_usd
        self.spent_usd = 0.0

    def charge(self, usd: float | None) -> None:
        self.spent_usd += usd or 0.0

    def check(self) -> None:
        if self.spent_usd >= self.limit_usd:
            raise BudgetExceeded(
                f"game cost cap reached: ${self.spent_usd:.4f} of ${self.limit_usd:.2f}"
            )


class MessagesAPI(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class Client(Protocol):
    @property
    def messages(self) -> MessagesAPI: ...


# --------------------------------------------------------------------- agent

NO_ACTION_REMINDER = (
    "You did not submit an action. Every reply must call submit_action exactly once. "
    "Submit your action now."
)


class ClaudeAgent:
    def __init__(
        self,
        client: Client | None = None,
        model: str = DEFAULT_MODEL,
        *,
        persona: str | None = None,
        strategy: str | None = None,
        think_tool: bool = True,
        strict: bool = True,
        max_calls: int = 6,
        max_tokens: int = 16_000,
        effort: str | None = None,
        on_call: Callable[[CallRecord], None] | None = None,
        budget: GameBudget | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if client is None:
            import anthropic  # deferred so tests and other agents never need credentials

            self.client: Any = anthropic.Anthropic()
        else:
            self.client = client
        self.model = model
        self.persona = persona
        self.strategy = strategy
        self.tools = build_tools(think_tool, strict)
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.effort = effort
        self.on_call = on_call
        self.budget = budget
        self.clock = clock

        self.notes = ""
        self.system_prompt: str | None = None
        self.records: list[CallRecord] = []
        self.fallbacks: list[Fallback] = []
        self.notes_updates = 0
        self.decision = 0

        self._seat = -1
        self._seq = -1
        self._convo: list[dict[str, Any]] | None = None
        self._calls = 0
        self._submit_id: str | None = None
        self._other_results: list[dict[str, Any]] = []
        self._rejection: Rejection | None = None
        self._notices: list[str] = []  # harness notes shown at the next decision

    @property
    def api_error_fallbacks(self) -> int:
        return sum(1 for f in self.fallbacks if f.reason == "api_error")

    # ---------------------------------------------------------------- protocol

    def act(
        self,
        observation: Observation,
        legal_actions: LegalActions,
        new_messages: list[ChatMessageView],
    ) -> tuple[Action, list[OutgoingMessage]]:
        # Chat arrives in observation.new_events, so `new_messages` isn't needed here.
        view = observation.view
        self._seat, self._seq = view.me, view.last_seq
        if self.system_prompt is None:
            self.system_prompt = build_system_prompt(
                view.config or GameConfig(), self.persona, self.strategy
            )

        if self._convo is not None and self._rejection is not None and self._submit_id:
            # A retry within the same decision: answer the rejected submit_action.
            r = self._rejection
            feedback = (
                f"REJECTED ({r.code}): {r.message}\n\nYour legal actions now:\n"
                f"{render_legal(r.legal_actions)}"
            )
            results = [
                *self._other_results,
                {
                    "type": "tool_result",
                    "tool_use_id": self._submit_id,
                    "content": feedback,
                    "is_error": True,
                },
            ]
            self._convo.append({"role": "user", "content": results})
            sent = [feedback]
        else:
            self.decision += 1
            self._calls = 0
            message = render_decision(observation, legal_actions, self.notes, self._notices)
            self._notices = []
            self._convo = [{"role": "user", "content": message}]
            sent = [message]
        self._rejection = None
        self._submit_id = None
        self._other_results = []
        return self._run(legal_actions, sent)

    def on_result(self, result: Accepted | Rejection) -> None:
        if isinstance(result, Rejection) and self._submit_id is not None:
            self._rejection = result  # retry in the same conversation
        else:
            self._convo = None  # decision over (or our own fallback failed: start fresh)
            self._rejection = None
            self._submit_id = None

    # -------------------------------------------------------------------- loop

    def _run(self, legal: LegalActions, sent: list[str]) -> tuple[Action, list[OutgoingMessage]]:
        assert self._convo is not None
        outgoing: list[OutgoingMessage] = []
        while self._calls < self.max_calls:
            if self.budget is not None:
                self.budget.check()
            self._calls += 1
            start = self.clock()
            try:
                response = self.client.messages.create(**self._request())
            except Exception as exc:  # the SDK has already retried transient errors
                if not _is_api_error(exc):
                    raise
                self._record(sent, None, self.clock() - start, "api_error", error=repr(exc))
                return self._fallback(legal, "api_error"), outgoing
            latency = self.clock() - start

            self._convo.append({"role": "assistant", "content": response.content})
            action, results = self._handle_tools(response, outgoing)
            self._record(sent, response, latency, "action" if action else "no_action")
            if action is not None:
                return action, outgoing

            # No usable action: answer every tool call, remind, and ask again.
            reminder = {"type": "text", "text": NO_ACTION_REMINDER}
            self._convo.append({"role": "user", "content": [*results, reminder]})
            sent = [str(r.get("content", "")) for r in results] + [NO_ACTION_REMINDER]
        return self._fallback(legal, "call_cap"), outgoing

    def _request(self) -> dict[str, Any]:
        assert self.system_prompt is not None
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # The breakpoint on the system prompt caches tools + system together.
            "system": [
                {
                    "type": "text",
                    "text": self.system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": self.tools,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "messages": list(self._convo or []),
        }
        if self.effort:
            request["output_config"] = {"effort": self.effort}
        return request

    def _handle_tools(
        self, response: Any, outgoing: list[OutgoingMessage]
    ) -> tuple[Action | None, list[dict[str, Any]]]:
        """Run chat, notes and think calls; parse the first submit_action. Returns the
        action (or None) and a tool_result for every call except an accepted action."""
        uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
        results: list[dict[str, Any]] = []
        action: Action | None = None
        submit_id: str | None = None

        def answer(block: Any, content: str, error: bool = False) -> None:
            result: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": content,
            }
            if error:
                result["is_error"] = True
            results.append(result)

        for block in uses:
            args = block.input if isinstance(block.input, dict) else {}
            match block.name:
                case "send_message":
                    text = str(args.get("text", ""))
                    to = parse_recipient(args.get("to"))
                    problem = None
                    if to is None:
                        problem = (
                            f'unknown recipient {args.get("to")!r} (use a seat number or "all")'
                        )
                    elif to == self._seat:
                        problem = "you can't message yourself"
                    if problem is not None:
                        # The decision may end with this reply, so also report it next time.
                        self._notices.append(f'Your message "{text[:80]}" was NOT sent: {problem}.')
                        answer(block, f"Not sent: {problem}.", True)
                        continue
                    assert to is not None
                    outgoing.append(OutgoingMessage(to=to, text=text))
                    answer(block, "Sent. Other players read it after your action.")
                case "update_notes":
                    text = str(args.get("notes", ""))
                    self.notes = text[:NOTES_LIMIT]
                    self.notes_updates += 1
                    cut = len(text) > NOTES_LIMIT
                    answer(
                        block,
                        f"Saved (truncated to {NOTES_LIMIT} characters)." if cut else "Saved.",
                    )
                case "think":
                    answer(block, "Noted.")
                case "submit_action":
                    if submit_id is not None:
                        answer(block, "Ignored: only one submit_action per reply.", True)
                        continue
                    try:
                        parsed = ACTION_ADAPTER.validate_python(args.get("action"))
                    except ValidationError as exc:
                        answer(block, f"INVALID_ACTION: {exc.errors()[0]['msg']}", True)
                        continue
                    action, submit_id = parsed, block.id
                case other:
                    answer(block, f"Unknown tool {other!r}.", True)

        if action is not None:
            self._submit_id = submit_id
            self._other_results = results
        return action, results

    # ----------------------------------------------------------------- helpers

    def _fallback(self, legal: LegalActions, reason: Literal["api_error", "call_cap"]) -> Action:
        action: Action = Pass() if Pass() in legal.actions else legal.actions[0]
        self.fallbacks.append(
            Fallback(
                seat=self._seat,
                decision=self.decision,
                reason=reason,
                action=action_to_json(action),
            )
        )
        self._convo = None
        self._submit_id = None
        return action

    def _record(
        self,
        sent: list[str],
        response: Any,
        latency_s: float,
        outcome: Literal["action", "no_action", "api_error"],
        error: str | None = None,
    ) -> None:
        content = list(getattr(response, "content", []) or [])
        usage = _usage_dict(getattr(response, "usage", None))
        record = CallRecord(
            seat=self._seat,
            decision=self.decision,
            call=self._calls,
            seq=self._seq,
            model=self.model,
            sent=sent,
            tool_calls=[
                {"name": b.name, "input": b.input}
                for b in content
                if getattr(b, "type", None) == "tool_use"
            ],
            thinking=[
                b.thinking
                for b in content
                if getattr(b, "type", None) == "thinking" and getattr(b, "thinking", "")
            ],
            text=[b.text for b in content if getattr(b, "type", None) == "text"],
            stop_reason=getattr(response, "stop_reason", None),
            usage=usage,
            cost_usd=cost_usd(self.model, usage) if response is not None else 0.0,
            latency_ms=round(latency_s * 1000, 1),
            outcome=outcome,
            error=error,
        )
        self.records.append(record)
        if self.budget is not None:
            self.budget.charge(record.cost_usd)
        if self.on_call is not None:
            self.on_call(record)


def parse_recipient(raw: Any) -> int | Literal["all"] | None:
    """Read a chat recipient leniently: 2, "2", "p2", " \"all\" " and "ALL" all work."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().strip("\"'").strip().lower()
    if cleaned == "all":
        return "all"
    cleaned = cleaned.removeprefix("p").removeprefix("seat").strip()
    return int(cleaned) if cleaned.isdigit() else None


def _usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        data: dict[str, Any] = usage.model_dump(mode="json", exclude_none=True)
        return data
    return dict(vars(usage))


def _is_api_error(exc: Exception) -> bool:
    try:
        import anthropic
    except ImportError:  # pragma: no cover
        return False
    return isinstance(exc, anthropic.APIError)
