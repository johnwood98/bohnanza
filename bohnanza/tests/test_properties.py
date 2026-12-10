"""Engine-wide invariants, checked over many seeded random games.

- card count is conserved after every step
- every game ends
- replay from the log reproduces every event and the final state
- each player's view, folded from visible events, matches the true state
- no player ever sees another player's private draw
- arbitrary (even malformed) input never raises and never breaks the invariants
"""

from __future__ import annotations

from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bohnanza.agents.random import RandomAgent
from bohnanza.api.views import build_view
from bohnanza.engine.actions import Accepted, Rejection
from bohnanza.engine.config import GameConfig
from bohnanza.engine.events import EventType
from bohnanza.engine.replay import record, replay_matches
from bohnanza.engine.rules import Game
from bohnanza.engine.state import Phase
from bohnanza.runner.game_runner import play_game

SETTINGS = settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
seeds = st.integers(min_value=0, max_value=2**32 - 1)
players = st.sampled_from([4, 5])


def check_conservation(game: Game) -> None:
    cards = game.state.all_cards()
    assert len(cards) == game.state.config.total_cards
    assert len({c.id for c in cards}) == len(cards)


def check_views(game: Game) -> None:
    s = game.state
    for me in range(s.config.num_players):
        v = build_view(game.events, me)
        assert v.my_hand == s.players[me].hand
        assert v.active_player == s.active_player
        assert v.phase == s.phase
        assert v.deck_size == len(s.deck)
        assert v.deck_exhaustions == s.deck_exhaustions
        assert v.discard == s.discard
        assert v.face_up == s.face_up
        assert [o.offer_id for o in v.open_offers] == [o.id for o in s.open_offers]
        for seat, (sv, p) in enumerate(zip(v.seats, s.players, strict=True)):
            assert sv.hand_size == len(p.hand), seat
            assert sv.coins == len(p.coins)
            assert sv.received == p.received
            assert [(f.bean, f.count) for f in sv.fields] == [
                (fld.bean, fld.count) for fld in p.fields
            ]


def check_private_draws(game: Game) -> None:
    for e in game.events:
        if e.type is EventType.CARDS_DRAWN and "cards" in e.payload:
            assert e.visibility == [e.payload["player"]]


def _random_game(seed: int, n: int, **kw: Any) -> Game:
    agents = [RandomAgent(f"{seed}:agent:{i}") for i in range(n)]
    return play_game(seed, agents, GameConfig(num_players=n), **kw).game


@SETTINGS
@given(seed=seeds, n=players)
def test_card_count_conserved_every_step(seed: int, n: int) -> None:
    game = _random_game(seed, n, after_step=check_conservation)
    assert game.state.phase is Phase.GAME_OVER


@SETTINGS
@given(seed=seeds, n=players)
def test_every_game_ends_and_replays_exactly(seed: int, n: int) -> None:
    game = _random_game(seed, n)
    assert game.is_over
    assert game.state.result is not None
    assert game.state.deck_exhaustions == game.state.config.max_exhaustions
    assert replay_matches(record(game), game)


@SETTINGS
@given(seed=seeds, n=players)
def test_views_match_state_and_hide_draws(seed: int, n: int) -> None:
    steps = 0

    def every_40_steps(game: Game) -> None:
        nonlocal steps
        steps += 1
        if steps % 40 == 0:
            check_views(game)

    game = _random_game(seed, n, after_step=every_40_steps)
    check_views(game)
    check_private_draws(game)


raw_actions = st.fixed_dictionaries(
    {
        "type": st.sampled_from(
            [
                "PlantFromHand",
                "PlantCard",
                "Harvest",
                "ProposeOffer",
                "AcceptOffer",
                "RejectOffer",
                "WithdrawOffer",
                "Pass",
                "Bogus",
            ]
        )
    },
    optional={
        "field": st.integers(-1, 3),
        "card_id": st.integers(-1, 131),
        "offer_id": st.integers(-1, 30),
        "card_ids": st.lists(st.integers(-1, 131), max_size=2),
        "still_discussing": st.booleans(),
        "transfers": st.lists(
            st.fixed_dictionaries(
                {
                    "from": st.integers(-1, 5),
                    "to": st.integers(-1, 5),
                    "item": st.one_of(
                        st.fixed_dictionaries(
                            {"kind": st.just("hand_card"), "card_id": st.integers(-1, 131)}
                        ),
                        st.fixed_dictionaries(
                            {"kind": st.just("face_up_card"), "slot": st.integers(-1, 2)}
                        ),
                        st.fixed_dictionaries(
                            {"kind": st.just("hand_bean"), "bean": st.sampled_from(["red", "x"])}
                        ),
                    ),
                }
            ),
            max_size=3,
        ),
    },
)


@settings(max_examples=60, deadline=None)
@given(
    seed=seeds,
    inputs=st.lists(st.tuples(st.integers(-1, 4), raw_actions), min_size=1, max_size=60),
)
def test_arbitrary_input_never_raises_and_still_replays(
    seed: int, inputs: list[tuple[int, dict[str, Any]]]
) -> None:
    game = Game.new(seed)
    for seat, raw in inputs:
        result = game.submit(seat, raw)
        assert isinstance(result, Accepted | Rejection)
        check_conservation(game)
    assert replay_matches(record(game), game)


def test_random_agents_actually_trade() -> None:
    games = [_random_game(seed, 4) for seed in range(5)]
    trades = sum(e.type is EventType.TRADE_EXECUTED for g in games for e in g.events)
    assert trades > 0
