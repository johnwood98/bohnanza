"""Replay: rebuild a game from its seed, config and log, and check it matches."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from bohnanza.engine.config import GameConfig
from bohnanza.engine.events import Event, EventType
from bohnanza.engine.rules import Game


class GameRecord(BaseModel):
    """Everything needed to replay a game. The seed is hidden from players, so it lives
    here rather than in any event."""

    seed: int
    config: GameConfig
    events: list[Event]


def record(game: Game, events: Sequence[Event] | None = None) -> GameRecord:
    return GameRecord(
        seed=game.state.seed,
        config=game.state.config,
        events=list(events if events is not None else game.events),
    )


def replay(rec: GameRecord) -> Game:
    """Feed every logged input (accepted actions, rejected actions, chat) back in order."""
    game = Game.new(rec.seed, rec.config)
    for event in rec.events:
        if event.type in (EventType.ACTION_ACCEPTED, EventType.ACTION_REJECTED):
            assert event.actor is not None
            game.submit(event.actor, event.payload["action"])
        elif event.type is EventType.CHAT_MESSAGE:
            assert event.actor is not None
            game.chat(event.actor, event.payload["to"], event.payload["text"])
    return game


def _strip(events: Sequence[Event]) -> list[Event]:
    return [e.model_copy(update={"timestamp": None}) for e in events]


def replay_matches(rec: GameRecord, original: Game | None = None) -> bool:
    """True if replaying the record reproduces every event (ignoring timestamps) and,
    when the original game is given, its final state."""
    replayed = replay(rec)
    if _strip(replayed.events) != _strip(rec.events):
        return False
    return original is None or replayed.state == original.state
