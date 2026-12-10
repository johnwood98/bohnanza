"""The five player calls. Humans and agents use the same interface.

`Table` owns the engine and the timestamped log. The engine never reads the clock;
the table stamps each event as it is written.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from bohnanza.api.views import PlayerView, ViewBuilder
from bohnanza.engine.actions import Accepted, Action, LegalActions, Rejection
from bohnanza.engine.events import Event, EventType
from bohnanza.engine.rules import Awaiting, Game


class Observation(BaseModel):
    view: PlayerView
    awaiting: Awaiting
    # Events this player can see that arrived since their previous observation,
    # including chat. Lets agents and humans see what happened in between.
    new_events: list[Event] = Field(default_factory=list)


class ChatMessageView(BaseModel):
    seq: int
    sender: int
    to: int | Literal["all"]
    text: str


class Table:
    def __init__(self, game: Game, clock: Callable[[], float] = time.time) -> None:
        self.game = game
        self.clock = clock
        self.log: list[Event] = []
        self._sync()

    def _sync(self) -> list[Event]:
        new = [
            e.model_copy(update={"timestamp": self.clock()})
            for e in self.game.events[len(self.log) :]
        ]
        self.log.extend(new)
        return new

    def session(self, player: int) -> PlayerSession:
        return PlayerSession(self, player)


class PlayerSession:
    def __init__(self, table: Table, player: int) -> None:
        self.table = table
        self.player = player
        self._builder = ViewBuilder(player)
        self._folded = 0  # how many log events the view builder has seen

    def get_observation(self) -> Observation:
        self.table._sync()
        fresh = [e for e in self.table.log[self._folded :] if e.visible_to(self.player)]
        view = self._builder.apply_all(fresh)
        self._folded = len(self.table.log)
        return Observation(
            view=view.model_copy(deep=True),
            awaiting=self.table.game.awaiting(),
            new_events=fresh,
        )

    def list_legal_actions(self) -> LegalActions:
        return self.table.game.legal_actions(self.player)

    def submit_action(self, action: Action | Mapping[str, Any]) -> Accepted | Rejection:
        result = self.table.game.submit(self.player, action)
        new = self.table._sync()
        if isinstance(result, Rejection):
            return result
        return Accepted(events=[e for e in new if e.visible_to(self.player)])

    def send_message(self, to: int | Literal["all"], text: str) -> Accepted | Rejection:
        result = self.table.game.chat(self.player, to, text)
        new = self.table._sync()
        if isinstance(result, Rejection):
            return result
        return Accepted(events=new)

    def read_messages(self, since_seq: int = -1) -> list[ChatMessageView]:
        self.table._sync()
        return [
            ChatMessageView(seq=e.seq, sender=e.actor, to=e.payload["to"], text=e.payload["text"])
            for e in self.table.log
            if e.type is EventType.CHAT_MESSAGE
            and e.seq > since_seq
            and e.actor is not None
            and e.visible_to(self.player)
        ]
