"""Deck exhaustion, reshuffles, game end and the tie-breaker."""

from bohnanza.engine.actions import Pass
from bohnanza.engine.cards import BeanType as B
from bohnanza.engine.events import EventType
from bohnanza.engine.rules import Game
from bohnanza.engine.state import Phase
from bohnanza.tests.helpers import (
    new_game,
    pass_round,
    phase,
    plant_all_received,
    set_field,
    set_hand,
    stack_deck,
    to_trading,
)


def _shrink_deck(game: Game, keep: int) -> None:
    """Move all but `keep` deck cards to the discard pile."""
    game.state.discard.extend(game.state.deck[keep:])
    del game.state.deck[keep:]


def test_running_out_reshuffles_discard_and_counts_exhaustion() -> None:
    game = new_game()
    to_trading(game)
    pass_round(game)
    _shrink_deck(game, 2)  # the draw takes 2, runs out, reshuffles, takes 1 more
    plant_all_received(game)
    assert game.state.deck_exhaustions == 1
    assert game.state.discard == []
    reshuffle = next(e for e in game.events if e.type is EventType.DECK_RESHUFFLED)
    assert len(game.state.deck) == reshuffle.payload["deck_size"] - 1  # third card drawn


def test_reshuffle_is_deterministic() -> None:
    def run() -> list[int]:
        game = new_game(seed=9)
        to_trading(game)
        pass_round(game)
        _shrink_deck(game, 1)
        plant_all_received(game)
        return [c.id for c in game.state.deck]

    assert run() == run()


def test_final_exhaustion_during_draw_ends_game_at_once() -> None:
    game = new_game()
    game.state.deck_exhaustions = 2
    a = game.state.active_player
    to_trading(game)
    pass_round(game)
    _shrink_deck(game, 1)
    hand_before = len(game.state.players[a].hand)
    plant_all_received(game)
    assert game.state.phase is Phase.GAME_OVER
    assert len(game.state.players[a].hand) == hand_before + 1  # drew 1, then stopped
    assert game.state.result is not None


def test_final_exhaustion_during_flip_finishes_the_turn_first() -> None:
    game = new_game()
    game.state.deck_exhaustions = 2
    _shrink_deck(game, 1)
    to_trading(game)
    # Only one card could be flipped, but trading and planting still happen.
    assert sum(c is not None for c in game.state.face_up) == 1
    assert game.state.game_ending
    assert game.state.phase is Phase.FLIP_AND_TRADE
    pass_round(game)
    plant_all_received(game)
    assert phase(game) is Phase.GAME_OVER
    assert not any(
        e.type is EventType.CARDS_DRAWN and e.payload["reason"] == "draw" for e in game.events
    )


def test_game_end_harvests_every_field_ignoring_protection() -> None:
    game = new_game()
    game.state.deck_exhaustions = 2
    for seat in range(4):
        set_field(game, seat, 0, None, 0)
        set_field(game, seat, 1, None, 0)
    other = (game.state.active_player + 1) % 4
    set_field(game, other, 0, B.RED, 1)
    set_field(game, other, 1, B.SOY, 4)  # soy: 4 cards for 2 coins
    _shrink_deck(game, 1)
    to_trading(game)
    pass_round(game)
    plant_all_received(game)
    assert game.state.phase is Phase.GAME_OVER
    assert all(f.count == 0 for p in game.state.players for f in p.fields)
    assert game.state.result is not None
    assert game.state.result.coins[other] == 2


def test_tie_breaks_on_cards_in_hand_then_seat_order() -> None:
    game = new_game()
    game.state.deck_exhaustions = 2
    for seat in range(4):
        set_field(game, seat, 0, None, 0)
        set_field(game, seat, 1, None, 0)
    a = game.state.active_player
    set_hand(game, a, [B.WAX, B.SOY])
    stack_deck(game, [B.BLUE])  # the only flip; wax x1 and blue x1 pay nothing
    _shrink_deck(game, 1)
    to_trading(game)
    pass_round(game)
    plant_all_received(game)
    result = game.state.result
    assert result is not None
    assert len(set(result.coins)) == 1  # everybody has 0 coins
    by_hand = sorted(range(4), key=lambda s: (-result.hand_sizes[s], (s - a) % 4))
    assert result.ranking == by_hand


def test_no_actions_after_game_over() -> None:
    game = new_game()
    game.state.deck_exhaustions = 2
    _shrink_deck(game, 1)
    to_trading(game)
    pass_round(game)
    plant_all_received(game)
    result = game.submit(0, Pass())
    assert not result.ok
    assert game.awaiting().player is None
