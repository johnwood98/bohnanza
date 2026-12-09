"""PlayerView: what one player can see, built only from the events visible to them.

Because the view is folded from filtered events and never from `GameState`, hidden
information can't leak into it unless an event's `visibility` is wrong.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, Field

from bohnanza.engine.cards import BeanType, Card
from bohnanza.engine.config import FIELDS_PER_PLAYER, FLIP_COUNT, GameConfig
from bohnanza.engine.events import Event, EventType
from bohnanza.engine.state import Phase


def _empty_face_up() -> list[Card | None]:
    return [None] * FLIP_COUNT


class FieldView(BaseModel):
    bean: BeanType | None = None
    count: int = 0


class SeatView(BaseModel):
    seat: int
    hand_size: int = 0
    fields: list[FieldView] = Field(
        default_factory=lambda: [FieldView() for _ in range(FIELDS_PER_PLAYER)]
    )
    coins: int = 0
    received: list[Card] = Field(default_factory=list)  # public: cards waiting to be planted


class OfferView(BaseModel):
    offer_id: int
    proposer: int
    participants: list[int]
    transfers: list[dict[str, Any]]


class PlayerView(BaseModel):
    me: int
    config: GameConfig | None = None  # public: rules, payout table, tick limit
    num_players: int = 0
    first_player: int = 0
    active_player: int = 0
    turn: int = 0
    phase: Phase = Phase.PLANT
    my_hand: list[Card] = Field(default_factory=list)
    seats: list[SeatView] = Field(default_factory=list)
    face_up: list[Card | None] = Field(default_factory=_empty_face_up)
    discard: list[Card] = Field(default_factory=list)
    deck_size: int = 0
    deck_exhaustions: int = 0
    open_offers: list[OfferView] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    last_seq: int = -1


def _card(data: dict[str, Any]) -> Card:
    return Card.model_validate(data)


class ViewBuilder:
    """Folds visible events into a `PlayerView`, one event at a time."""

    def __init__(self, me: int) -> None:
        self.view = PlayerView(me=me)

    def apply_all(self, events: Iterable[Event]) -> PlayerView:
        for event in events:
            self.apply(event)
        return self.view

    def apply(self, event: Event) -> None:
        v = self.view
        if not event.visible_to(v.me) or event.seq <= v.last_seq:
            return
        v.last_seq = event.seq
        p = event.payload
        match event.type:
            case EventType.GAME_STARTED:
                v.config = GameConfig.model_validate(p["config"])
                v.num_players = p["num_players"]
                v.first_player = p["first_player"]
                v.active_player = p["first_player"]
                v.deck_size = p["deck_size"]
                v.seats = [SeatView(seat=i) for i in range(v.num_players)]
            case EventType.PHASE_STARTED:
                v.phase = Phase(p["phase"])
                v.active_player = p["active_player"]
                v.turn = p["turn"]
                if v.phase is Phase.PLANT_RECEIVED:
                    v.seats[v.active_player].received += [
                        _card(c) for c in p.get("kept_face_up", [])
                    ]
                    v.face_up = [None] * FLIP_COUNT
            case EventType.CARDS_DRAWN:
                seat = v.seats[p["player"]]
                seat.hand_size += p["count"]
                v.deck_size = p["deck_size"]
                if p["player"] == v.me and "cards" in p:
                    v.my_hand += [_card(c) for c in p["cards"]]
            case EventType.CARDS_FLIPPED:
                v.face_up = [_card(c) if c else None for c in p["cards"]]
                v.deck_size = p["deck_size"]
            case EventType.DECK_EXHAUSTED:
                v.deck_exhaustions = p["exhaustions"]
                if p["game_ending"]:
                    v.deck_size = 0
            case EventType.DECK_RESHUFFLED:
                v.deck_exhaustions = p["exhaustions"]
                v.deck_size = p["deck_size"]
                v.discard = []
            case EventType.CARD_PLANTED:
                self._planted(p)
            case EventType.FIELD_HARVESTED:
                seat = v.seats[p["player"]]
                seat.fields[p["field"]] = FieldView()
                seat.coins += p["coins"]
                v.discard += [_card(c) for c in p["discarded"]]
            case EventType.OFFER_PROPOSED:
                v.open_offers.append(
                    OfferView(
                        offer_id=p["offer_id"],
                        proposer=p["proposer"],
                        participants=p["participants"],
                        transfers=p["transfers"],
                    )
                )
            case EventType.OFFER_RESOLVED:
                v.open_offers = [o for o in v.open_offers if o.offer_id != p["offer_id"]]
            case EventType.TRADE_EXECUTED:
                for t in p["transfers"]:
                    card = _card(t["card"])
                    if t["source"] == "hand":
                        v.seats[t["from"]].hand_size -= 1
                        if t["from"] == v.me:
                            v.my_hand = [c for c in v.my_hand if c.id != card.id]
                    else:
                        v.face_up[t["slot"]] = None
                    v.seats[t["to"]].received.append(card)
            case EventType.GAME_ENDED:
                v.phase = Phase.GAME_OVER
                v.result = dict(p)
            case _:
                pass  # ActionAccepted, ActionRejected, ChatMessage: no board change

    def _planted(self, p: dict[str, Any]) -> None:
        v = self.view
        seat = v.seats[p["player"]]
        card = _card(p["card"])
        field = seat.fields[p["field"]]
        seat.fields[p["field"]] = FieldView(bean=card.bean, count=field.count + 1)
        if p["source"] == "hand":
            seat.hand_size -= 1
            if p["player"] == v.me:
                v.my_hand = [c for c in v.my_hand if c.id != card.id]
        elif p["source"] == "received":
            seat.received = [c for c in seat.received if c.id != card.id]


def build_view(events: Iterable[Event], me: int) -> PlayerView:
    return ViewBuilder(me).apply_all(events)
