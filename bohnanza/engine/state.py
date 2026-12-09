"""The full hidden-information game state. Only the engine touches it."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from bohnanza.engine.actions import Transfer
from bohnanza.engine.cards import BeanType, Card
from bohnanza.engine.config import FIELDS_PER_PLAYER, FLIP_COUNT, GameConfig


def _empty_face_up() -> list[Card | None]:
    return [None] * FLIP_COUNT


class Phase(StrEnum):
    PLANT = "plant"
    FLIP_AND_TRADE = "flip_and_trade"
    PLANT_RECEIVED = "plant_received"
    DRAW = "draw"
    GAME_OVER = "game_over"


class BeanField(BaseModel):
    cards: list[Card] = Field(default_factory=list)

    @property
    def bean(self) -> BeanType | None:
        return self.cards[0].bean if self.cards else None

    @property
    def count(self) -> int:
        return len(self.cards)


class PlayerState(BaseModel):
    hand: list[Card] = Field(default_factory=list)  # order is fixed by the rules
    fields: list[BeanField] = Field(
        default_factory=lambda: [BeanField() for _ in range(FIELDS_PER_PLAYER)]
    )
    coins: list[Card] = Field(default_factory=list)  # coins are cards turned over
    received: list[Card] = Field(default_factory=list)  # to plant in Plant received cards


class Offer(BaseModel):
    id: int
    proposer: int
    transfers: list[Transfer]
    accepted_by: list[int]
    chosen_cards: dict[int, list[int]] = Field(default_factory=dict)  # seat -> card ids

    @property
    def participants(self) -> list[int]:
        return sorted({p for t in self.transfers for p in (t.from_, t.to)})


class GameResult(BaseModel):
    coins: list[int]
    hand_sizes: list[int]
    ranking: list[int]  # seats, winner first
    winner: int


class GameState(BaseModel):
    config: GameConfig
    seed: int
    event_seq: int = 0

    deck: list[Card]
    discard: list[Card] = Field(default_factory=list)
    deck_exhaustions: int = 0
    game_ending: bool = False  # the last allowed exhaustion has happened

    players: list[PlayerState]
    first_player: int
    active_player: int
    turn: int = 1
    phase: Phase = Phase.PLANT
    plants_this_turn: int = 0
    face_up: list[Card | None] = Field(default_factory=_empty_face_up)

    open_offers: list[Offer] = Field(default_factory=list)
    next_offer_id: int = 0
    negotiation_tick: int = 0
    tick_slot: int = 0  # position in seat order within the current tick
    passes_this_tick: list[int] = Field(default_factory=list)

    result: GameResult | None = None

    def all_cards(self) -> list[Card]:
        """Every card in the game, wherever it is. Used by the conservation invariant."""
        cards = list(self.deck) + list(self.discard)
        cards += [c for c in self.face_up if c is not None]
        for p in self.players:
            cards += p.hand + p.coins + p.received
            for f in p.fields:
                cards += f.cards
        return cards
