"""Events: the append-only log. Every state change emits one or more events."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

PUBLIC: Literal["public"] = "public"


class EventType(StrEnum):
    GAME_STARTED = "GameStarted"
    PHASE_STARTED = "PhaseStarted"
    ACTION_ACCEPTED = "ActionAccepted"
    ACTION_REJECTED = "ActionRejected"
    CARD_PLANTED = "CardPlanted"
    FIELD_HARVESTED = "FieldHarvested"
    CARDS_FLIPPED = "CardsFlipped"
    CARDS_DRAWN = "CardsDrawn"
    DECK_EXHAUSTED = "DeckExhausted"
    DECK_RESHUFFLED = "DeckReshuffled"
    OFFER_PROPOSED = "OfferProposed"
    OFFER_RESOLVED = "OfferResolved"
    TRADE_EXECUTED = "TradeExecuted"
    CHAT_MESSAGE = "ChatMessage"
    GAME_ENDED = "GameEnded"


Visibility = Literal["public"] | list[int]


class Event(BaseModel):
    """One log line. `visibility` is "public" or the seats that may see it.

    An empty list means no player sees it; the evaluator always sees everything.
    `timestamp` is filled in by the session layer, never by the engine.
    """

    model_config = ConfigDict(frozen=True)

    seq: int
    type: EventType
    actor: int | None
    payload: dict[str, Any]
    visibility: Visibility
    timestamp: float | None = None

    def visible_to(self, player: int) -> bool:
        return self.visibility == PUBLIC or player in self.visibility
