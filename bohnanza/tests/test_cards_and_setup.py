"""Card data, config, and setup (spec: Card data; Turn flow, Setup)."""

import pytest

from bohnanza.engine.cards import DEFAULT_PAYOUTS, BeanType, build_deck, coins_for
from bohnanza.engine.config import GameConfig
from bohnanza.engine.rules import Game
from bohnanza.engine.state import Phase


def test_default_deck_has_130_cards_and_no_coffee() -> None:
    deck = build_deck(GameConfig().card_counts)
    assert len(deck) == 130
    assert len({c.id for c in deck}) == 130
    assert sum(c.bean is BeanType.WAX for c in deck) == 22
    assert sum(c.bean is BeanType.COCOA for c in deck) == 4


@pytest.mark.parametrize(
    ("bean", "count", "coins"),
    [
        (BeanType.BLUE, 3, 0),
        (BeanType.BLUE, 4, 1),
        (BeanType.BLUE, 9, 3),
        (BeanType.BLUE, 15, 4),
        (BeanType.GARDEN, 1, 0),
        (BeanType.GARDEN, 2, 2),
        (BeanType.GARDEN, 4, 3),  # no 4-coin value: pays the highest threshold reached
        (BeanType.COCOA, 2, 1),
        (BeanType.COCOA, 3, 3),
        (BeanType.RED, 5, 4),
    ],
)
def test_payout_is_highest_threshold_reached(bean: BeanType, count: int, coins: int) -> None:
    assert coins_for(DEFAULT_PAYOUTS[bean], count) == coins


def test_config_rejects_unimplemented_modes_and_bad_player_counts() -> None:
    with pytest.raises(ValueError):
        GameConfig(options_enabled=True)
    with pytest.raises(ValueError):
        GameConfig(multiparty_trades=True)
    with pytest.raises(ValueError):
        GameConfig(num_players=3)


def test_setup_deals_five_cards_and_starts_in_plant() -> None:
    game = Game.new(seed=3)
    assert all(len(p.hand) == 5 for p in game.state.players)
    assert len(game.state.deck) == 130 - 20
    assert game.state.phase is Phase.PLANT
    assert game.state.active_player == game.state.first_player


def test_one_seed_fixes_deck_and_first_player() -> None:
    a, b = Game.new(seed=42), Game.new(seed=42)
    assert a.state == b.state
    firsts = {Game.new(seed=s).state.first_player for s in range(40)}
    assert len(firsts) > 1  # the first player is not always seat 0
