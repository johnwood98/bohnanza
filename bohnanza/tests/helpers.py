"""Helpers for scenario tests: set up a specific position without breaking card counts.

Every helper moves real cards from the deck, so the conservation invariant still holds.
"""

from __future__ import annotations

from typing import Any

from bohnanza.engine.actions import Accepted, Action, Rejection
from bohnanza.engine.cards import BeanType, Card
from bohnanza.engine.config import GameConfig
from bohnanza.engine.rules import Game
from bohnanza.engine.state import BeanField, Phase


def phase(game: Game) -> Phase:
    """The current phase (a call, so type checkers don't narrow it between actions)."""
    return game.state.phase


def new_game(seed: int = 1, **config: Any) -> Game:
    return Game.new(seed, GameConfig(**config))


def pull(game: Game, bean: BeanType) -> Card:
    """Take a card of `bean` out of the deck (or discard pile)."""
    for pile in (game.state.deck, game.state.discard):
        for card in pile:
            if card.bean == bean:
                pile.remove(card)
                return card
    raise AssertionError(f"no {bean} left in deck or discard")


def set_hand(game: Game, seat: int, beans: list[BeanType]) -> list[Card]:
    """Replace a hand. Old hand cards go to the bottom of the deck."""
    player = game.state.players[seat]
    game.state.deck.extend(player.hand)
    player.hand = [pull(game, b) for b in beans]
    return player.hand


def set_field(game: Game, seat: int, field: int, bean: BeanType | None, count: int) -> None:
    player = game.state.players[seat]
    game.state.deck.extend(player.fields[field].cards)
    player.fields[field] = BeanField(cards=[pull(game, bean) for _ in range(count)] if bean else [])


def stack_deck(game: Game, beans: list[BeanType]) -> list[Card]:
    """Put cards of these beans on top of the deck, in order."""
    cards = [pull(game, b) for b in beans]
    game.state.deck[:0] = cards
    return cards


def ok(result: Accepted | Rejection) -> Accepted:
    assert isinstance(result, Accepted), f"expected accept, got {result}"
    return result


def rejected(result: Accepted | Rejection, code: str) -> Rejection:
    assert isinstance(result, Rejection), f"expected rejection {code}, got accept"
    assert result.code == code, f"expected {code}, got {result.code}: {result.message}"
    return result


def act(game: Game, action: Action) -> Accepted | Rejection:
    """Submit for whoever the engine is waiting on."""
    seat = game.awaiting().player
    assert seat is not None
    return game.submit(seat, action)


def to_trading(game: Game, flips: list[BeanType] | None = None) -> None:
    """From the start of a turn, plant one card and pass, so the engine is in Flip and trade."""
    from bohnanza.engine.actions import Pass, PlantFromHand

    assert game.state.phase is Phase.PLANT
    if flips:
        stack_deck(game, flips)
    seat = game.state.active_player
    for f in (0, 1):
        set_field(game, seat, f, None, 0)
    ok(game.submit(seat, PlantFromHand(field=0)))
    if phase(game) is Phase.PLANT:
        ok(game.submit(seat, Pass()))
    assert phase(game) is Phase.FLIP_AND_TRADE


def pass_round(game: Game) -> None:
    """Every remaining seat in this tick passes."""
    from bohnanza.engine.actions import Pass

    start_tick = game.state.negotiation_tick
    while game.state.phase is Phase.FLIP_AND_TRADE and game.state.negotiation_tick == start_tick:
        ok(act(game, Pass()))


def plant_all_received(game: Game) -> None:
    """Plant every received card, harvesting when no field fits."""
    from bohnanza.engine.actions import Harvest, PlantCard

    while game.state.phase is Phase.PLANT_RECEIVED:
        seat = game.awaiting().player
        assert seat is not None
        me = game.state.players[seat]
        card = me.received[0]
        fits = [i for i, f in enumerate(me.fields) if f.bean in (None, card.bean)]
        if fits:
            ok(game.submit(seat, PlantCard(card_id=card.id, field=fits[0])))
        else:
            legal = game.legal_actions(seat).actions
            ok(game.submit(seat, next(a for a in legal if isinstance(a, Harvest))))
