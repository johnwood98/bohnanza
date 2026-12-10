"""GameRunner: the scheduler that drives one game.

It asks the engine whose input is pending (`awaiting`), calls that seat's agent,
applies the result, and repeats. Seats can be any mix of agents and humans.

Reliability: if a seat's actions are rejected `max_consecutive_rejections` times in a
row, the runner submits a fallback for it (`Pass` if legal, otherwise the first legal
action) and records an incident. Milestone 3 adds model-level retries on top.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from bohnanza.agents.base import Agent, OutgoingMessage, ResultAware
from bohnanza.api.session import Table
from bohnanza.engine.actions import Action, Pass, Rejection
from bohnanza.engine.config import GameConfig
from bohnanza.engine.rules import Game
from bohnanza.engine.state import GameResult


class GameStalled(RuntimeError):
    """The runner hit a safety limit. This is a harness bug, not a player mistake."""


class Incident(BaseModel):
    seat: int
    decision: int
    kind: Literal["fallback"]
    detail: str


class LLMUsage(BaseModel):
    """API usage of the LLM seats in one game."""

    api_calls: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    latencies_ms: list[float] = Field(default_factory=list)
    decisions: int = 0
    notes_updates: int = 0
    api_error_fallbacks: int = 0
    call_cap_fallbacks: int = 0


class GameOutcome(BaseModel):
    """One finished game, as a tournament records it."""

    game_id: str
    seed: int
    seats: list[str]  # agent name per seat
    result: GameResult | None = None
    turns: int = 0
    decisions: int = 0
    rejections: int = 0
    incidents: list[Incident] = Field(default_factory=list)
    trades: int = 0
    duration_s: float = 0.0
    replay_ok: bool | None = None
    log_path: str | None = None
    error: str | None = None
    # Set when the game finished (or stopped) but must not count in the results.
    invalid: str | None = None
    llm: LLMUsage | None = None  # totals over every LLM seat in the game
    trace_path: str | None = None


class GameRunner:
    def __init__(
        self,
        agents: Sequence[Agent],
        config: GameConfig | None = None,
        *,
        max_decisions: int = 50_000,
        max_consecutive_rejections: int = 3,
        after_step: Callable[[Game], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config or GameConfig(num_players=len(agents))
        if len(agents) != self.config.num_players:
            raise ValueError(f"need {self.config.num_players} agents, got {len(agents)}")
        self.agents = list(agents)
        self.max_decisions = max_decisions
        self.max_consecutive_rejections = max_consecutive_rejections
        self.after_step = after_step
        self.clock = clock
        self.incidents: list[Incident] = []
        self.table: Table | None = None  # set by run(), so a stopped game can still be saved
        self.decisions = 0
        self.rejections = 0

    def run(self, seed: int) -> Table:
        game = Game.new(seed, self.config)
        table = Table(game, self.clock)
        self.table = table
        sessions = [table.session(seat) for seat in range(self.config.num_players)]
        last_seen = [-1] * self.config.num_players
        streak = 0

        while self.decisions < self.max_decisions:
            seat = game.awaiting().player
            if seat is None:
                return table
            session = sessions[seat]
            agent = self.agents[seat]
            legal = session.list_legal_actions()

            action: Action
            outgoing: list[OutgoingMessage] = []
            if streak >= self.max_consecutive_rejections:
                action = Pass() if Pass() in legal.actions else legal.actions[0]
                self.incidents.append(
                    Incident(
                        seat=seat,
                        decision=self.decisions,
                        kind="fallback",
                        detail=f"{streak} rejections in a row; submitted {action.type}",
                    )
                )
            else:
                messages = session.read_messages(last_seen[seat])
                if messages:
                    last_seen[seat] = messages[-1].seq
                action, outgoing = agent.act(session.get_observation(), legal, messages)

            for msg in outgoing:
                session.send_message(msg.to, msg.text)
            result = session.submit_action(action)
            self.decisions += 1
            if isinstance(agent, ResultAware):
                agent.on_result(result)
            if isinstance(result, Rejection):
                self.rejections += 1
                streak += 1
                if streak > self.max_consecutive_rejections:
                    raise GameStalled(f"seat {seat}: even the fallback action was rejected")
            else:
                streak = 0
            if self.after_step is not None:
                self.after_step(game)
        raise GameStalled(f"game did not finish within {self.max_decisions} decisions")


def play_game(
    seed: int,
    agents: Sequence[Agent],
    config: GameConfig | None = None,
    *,
    max_decisions: int = 50_000,
    after_step: Callable[[Game], None] | None = None,
) -> Table:
    """Run one game and return its table. Convenience wrapper around `GameRunner`."""
    runner = GameRunner(agents, config, max_decisions=max_decisions, after_step=after_step)
    return runner.run(seed)
