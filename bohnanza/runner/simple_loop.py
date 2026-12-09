"""Minimal game loop for milestone 1 (the CLI and tests). `GameRunner` replaces it in
milestone 2."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from bohnanza.agents.base import Agent, ResultAware
from bohnanza.api.session import Table
from bohnanza.engine.actions import Rejection
from bohnanza.engine.config import GameConfig
from bohnanza.engine.rules import Game


class GameStalled(RuntimeError):
    """The loop hit its safety limits. This is a harness bug, not a player mistake."""


def play_game(
    seed: int,
    agents: Sequence[Agent],
    config: GameConfig | None = None,
    *,
    max_decisions: int = 50_000,
    max_consecutive_rejections: int = 20,
    after_step: Callable[[Game], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> Table:
    config = config or GameConfig(num_players=len(agents))
    if len(agents) != config.num_players:
        raise ValueError(f"need {config.num_players} agents, got {len(agents)}")
    game = Game.new(seed, config)
    table = Table(game) if clock is None else Table(game, clock)
    sessions = [table.session(seat) for seat in range(config.num_players)]
    last_seen = [-1] * config.num_players
    rejections = 0

    for _ in range(max_decisions):
        seat = game.awaiting().player
        if seat is None:
            return table
        session = sessions[seat]
        messages = session.read_messages(last_seen[seat])
        if messages:
            last_seen[seat] = messages[-1].seq
        action, outgoing = agents[seat].act(
            session.get_observation(), session.list_legal_actions(), messages
        )
        for msg in outgoing:
            session.send_message(msg.to, msg.text)
        result = session.submit_action(action)
        agent = agents[seat]
        if isinstance(agent, ResultAware):
            agent.on_result(result)
        if isinstance(result, Rejection):
            rejections += 1
            if rejections > max_consecutive_rejections:
                raise GameStalled(f"seat {seat} was rejected {rejections} times in a row")
        else:
            rejections = 0
        if after_step is not None:
            after_step(game)
    raise GameStalled(f"game did not finish within {max_decisions} decisions")
