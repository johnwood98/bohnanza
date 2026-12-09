"""Plant phase, harvesting and the bean-protection rule."""

from bohnanza.engine.actions import Harvest, Pass, PlantFromHand
from bohnanza.engine.cards import BeanType as B
from bohnanza.engine.events import EventType
from bohnanza.engine.state import Phase
from bohnanza.tests.helpers import new_game, ok, rejected, set_field, set_hand


def test_must_plant_first_card_before_passing() -> None:
    game = new_game()
    seat = game.state.active_player
    rejected(game.submit(seat, Pass()), "MUST_PLANT")


def test_plants_front_card_into_chosen_field() -> None:
    game = new_game()
    seat = game.state.active_player
    hand = list(set_hand(game, seat, [B.RED, B.BLUE, B.SOY]))
    set_field(game, seat, 0, None, 0)
    set_field(game, seat, 1, None, 0)
    ok(game.submit(seat, PlantFromHand(field=1)))
    me = game.state.players[seat]
    assert me.fields[1].cards == [hand[0]]
    assert [c.bean for c in me.hand] == [B.BLUE, B.SOY]
    assert game.state.phase is Phase.PLANT  # may plant a second card


def test_second_plant_moves_on_to_flip_and_trade() -> None:
    game = new_game()
    seat = game.state.active_player
    set_hand(game, seat, [B.RED, B.RED, B.SOY])
    set_field(game, seat, 0, None, 0)
    ok(game.submit(seat, PlantFromHand(field=0)))
    ok(game.submit(seat, PlantFromHand(field=0)))
    assert game.state.players[seat].fields[0].count == 2
    assert game.state.phase is Phase.FLIP_AND_TRADE


def test_pass_after_one_plant_moves_on() -> None:
    game = new_game()
    seat = game.state.active_player
    set_hand(game, seat, [B.RED, B.SOY])
    set_field(game, seat, 0, None, 0)
    ok(game.submit(seat, PlantFromHand(field=0)))
    ok(game.submit(seat, Pass()))
    assert game.state.phase is Phase.FLIP_AND_TRADE


def test_cannot_plant_on_a_different_bean() -> None:
    game = new_game()
    seat = game.state.active_player
    set_hand(game, seat, [B.RED])
    set_field(game, seat, 0, B.BLUE, 2)
    set_field(game, seat, 1, B.SOY, 2)
    rej = rejected(game.submit(seat, PlantFromHand(field=0)), "ILLEGAL_FIELD")
    # No field fits, so the only legal moves are harvests.
    assert {a.type for a in rej.legal_actions.actions} == {"Harvest"}


def test_invalid_field_index_is_rejected() -> None:
    game = new_game()
    rejected(game.submit(game.state.active_player, PlantFromHand(field=2)), "INVALID_FIELD")


def test_harvest_pays_coins_and_discards_the_rest() -> None:
    game = new_game()
    seat = game.state.active_player
    set_field(game, seat, 0, B.RED, 3)  # red: 2 for 1 coin, 3 for 2 coins
    discard_before = len(game.state.discard)
    result = ok(game.submit(seat, Harvest(field=0)))
    me = game.state.players[seat]
    assert len(me.coins) == 2
    assert me.fields[0].count == 0
    assert len(game.state.discard) == discard_before + 1
    harvested = next(e for e in result.events if e.type is EventType.FIELD_HARVESTED)
    assert harvested.payload["coins"] == 2


def test_bean_protection_blocks_single_bean_field() -> None:
    game = new_game()
    seat = game.state.active_player
    set_field(game, seat, 0, B.RED, 1)
    set_field(game, seat, 1, B.BLUE, 3)
    rej = rejected(game.submit(seat, Harvest(field=0)), "BEAN_PROTECTION")
    assert rej.message == (
        "Field 0 has 1 bean while field 1 has 3, so field 0 is protected. Harvest field 1 instead."
    )
    ok(game.submit(seat, Harvest(field=1)))
    ok(game.submit(seat, Harvest(field=0)))  # now nothing protects it


def test_two_single_bean_fields_can_both_be_harvested() -> None:
    game = new_game()
    seat = game.state.active_player
    set_field(game, seat, 0, B.RED, 1)
    set_field(game, seat, 1, B.BLUE, 1)
    ok(game.submit(seat, Harvest(field=0)))


def test_empty_field_cannot_be_harvested() -> None:
    game = new_game()
    seat = game.state.active_player
    set_field(game, seat, 0, None, 0)
    rejected(game.submit(seat, Harvest(field=0)), "EMPTY_FIELD")


def test_harvest_does_not_end_the_plant_phase() -> None:
    game = new_game()
    seat = game.state.active_player
    set_field(game, seat, 0, B.RED, 2)
    ok(game.submit(seat, Harvest(field=0)))
    assert game.state.phase is Phase.PLANT
    assert game.awaiting().player == seat


def test_only_the_awaited_player_can_harvest() -> None:
    game = new_game()
    other = (game.state.active_player + 1) % 4
    set_field(game, other, 0, B.RED, 2)
    rejected(game.submit(other, Harvest(field=0)), "NOT_YOUR_TURN")


def test_empty_hand_skips_plant_phase() -> None:
    game = new_game()
    seat = game.state.active_player
    set_hand(game, seat, [])
    set_field(game, seat, 0, None, 0)
    set_field(game, seat, 1, None, 0)
    # Start a fresh plant phase through the engine's own transition.
    game._start_plant_phase()
    assert game.state.phase is Phase.FLIP_AND_TRADE
