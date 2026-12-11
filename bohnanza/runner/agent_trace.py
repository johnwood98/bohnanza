"""Claude seats in a game: the agent trace file, the live terminal view, and usage totals.

The agent trace (`<game>.agent.jsonl`) sits next to the game log. It is not part of the
deterministic event log: model replies differ run to run, so they never enter replay.
Line 1 per Claude seat is a header with the system prompt and tools (written once);
then one line per API call (`CallRecord`) and one per fallback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from bohnanza.agents.claude_agent import CallRecord, ClaudeAgent
from bohnanza.agents.claude_prompts import PROMPT_VERSION
from bohnanza.runner.game_runner import LLMUsage

THOUGHT_PREVIEW = 600


class TraceWriter:
    def __init__(self, path: Path | None, game_id: str, live: TextIO | None = sys.stdout) -> None:
        self.path = path
        self.game_id = game_id
        self.live = live
        self.total_usd = 0.0
        self._headers: set[int] = set()
        self._agents: dict[int, ClaudeAgent] = {}
        self._fh: TextIO | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = path.open("w", encoding="utf-8")

    def attach(self, agent: ClaudeAgent) -> None:
        """Route this agent's call records here."""
        agent.on_call = lambda record: self._on_call(agent, record)

    def _write(self, data: dict[str, Any]) -> None:
        if self._fh is not None:
            self._fh.write(json.dumps(data) + "\n")
            self._fh.flush()  # a stopped game keeps everything written so far

    def _on_call(self, agent: ClaudeAgent, record: CallRecord) -> None:
        if record.seat not in self._headers:
            self._headers.add(record.seat)
            self._agents[record.seat] = agent
            self._write(
                {
                    "kind": "header",
                    "game_id": self.game_id,
                    "seat": record.seat,
                    "model": agent.model,
                    "prompt_version": PROMPT_VERSION,
                    "strategy": agent.strategy,
                    "system_prompt": agent.system_prompt,
                    "tools": agent.tools,
                }
            )
        self._write({"kind": "call", **record.model_dump(mode="json")})
        self.total_usd += record.cost_usd or 0.0
        if self.live is not None:
            self.live.write(self.format_live(record) + "\n")
            self.live.flush()

    def format_live(self, r: CallRecord) -> str:
        head = f"[{self.game_id} p{r.seat} d{r.decision}.{r.call}]"
        lines = []
        if r.sent and r.sent[0].startswith(("REJECTED", "INVALID_ACTION")):
            lines.append(f"{head} ↳ {r.sent[0].splitlines()[0]}")
        for text in r.thinking:
            lines.append(f"    thinking: {_squash(text)}")
        parts = []
        for call in r.tool_calls:
            args = call["input"]
            if call["name"] == "think":
                lines.append(f"    think: {_squash(str(args.get('thought', '')))}")
            elif call["name"] == "send_message":
                parts.append(f'chat→{args.get("to")} "{_squash(str(args.get("text", "")), 120)}"')
            elif call["name"] == "update_notes":
                parts.append("notes updated")
            elif call["name"] == "submit_action":
                parts.insert(0, json.dumps(args.get("action"), separators=(",", ":")))
        if r.outcome == "api_error":
            parts.insert(0, f"API ERROR {r.error}")
        elif r.outcome == "no_action":
            parts.insert(0, "(no action)")
        cost = f"${r.cost_usd:.4f}" if r.cost_usd is not None else "$?"
        lines.append(
            f"{head} {' | '.join(parts)} | {cost} {r.latency_ms / 1000:.1f}s "
            f"| total ${self.total_usd:.4f}"
        )
        return "\n".join(lines)

    def close(self) -> None:
        for agent in self._agents.values():
            for f in agent.fallbacks:
                self._write({"kind": "fallback", **f.model_dump(mode="json")})
            self._write({"kind": "final_notes", "seat": agent._seat, "notes": agent.notes})
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def usage_totals(agents: list[ClaudeAgent]) -> LLMUsage:
    u = LLMUsage()
    for agent in agents:
        u.decisions += agent.decision
        u.notes_updates += agent.notes_updates
        u.api_error_fallbacks += agent.api_error_fallbacks
        u.call_cap_fallbacks += sum(f.reason == "call_cap" for f in agent.fallbacks)
        for r in agent.records:
            u.api_calls += 1
            u.cost_usd += r.cost_usd or 0.0
            u.input_tokens += r.usage.get("input_tokens") or 0
            u.cache_read_tokens += r.usage.get("cache_read_input_tokens") or 0
            u.cache_write_tokens += r.usage.get("cache_creation_input_tokens") or 0
            u.output_tokens += r.usage.get("output_tokens") or 0
            u.latencies_ms.append(r.latency_ms)
    return u


def _squash(text: str, limit: int = THOUGHT_PREVIEW) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
