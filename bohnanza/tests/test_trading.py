"""Flip and trade: flips, negotiation ticks, offers, and Plant received cards."""

from bohnanza.engine.actions import (
    AcceptOffer,
    FaceUpCard,
    HandBean,
    HandCard,
    Pass,
    PlantCard,
    ProposeOffer,
    RejectOffer,
    Transfer,
    WithdrawOffer,
)
from bohnanza.engine.cards import BeanType as B
from bohnanza.engine.events import EventType
from bohnanza.engine.rules import Game
from bohnanza.engine.state import Phase
from bohnanza.tests.helpers import (
    act,
    new_game,
    ok,
    pass_round,
    phase,
    plant_all_received,
    rejected,
    set_field,
    set_hand,
    to_trading,
)


def _seats(game: Game) -> tuple[int, int, int]:
    a = game.state.active_player
    return a, (a + 1) % 4, (a + 2) % 4


def test_flip_puts_two_cards_face_up() -> None:
    game = new_game()
    to_trading(game, flips=[B.CHILI, B.GREEN])
    assert [c.bean for c in game.state.face_up if c] == [B.CHILI, B.GREEN]


def test_slots_go_in_seat_order_from_active_player() -> None:
    game = new_game()
    to_trading(game)
    a, b, c = _seats(game)
    assert game.awaiting().player == a
    ok(game.submit(a, Pass()))
    assert game.awaiting().player == b
    rejected(game.submit(a, Pass()), "NOT_YOUR_TURN")  # one action per slot
    ok(game.submit(b, Pass()))
    assert game.awaiting().player == c


def test_trading_ends_when_everyone_passes_in_one_tick() -> None:
    game = new_game()
    to_trading(game, flips=[B.CHILI, B.GREEN])
    pass_round(game)
    # Kept face-up cards go to the active player to plant.
    assert game.state.phase is Phase.PLANT_RECEIVED
    received = game.state.players[game.state.active_player].received
    assert [c.bean for c in received] == [B.CHILI, B.GREEN]


def test_trading_ends_at_max_ticks_and_offers_expire() -> None:
    game = new_game(max_ticks=2)
    to_trading(game, flips=[B.CHILI, B.GREEN])
    a, b, _ = _seats(game)
    ok(act(game, ProposeOffer(transfers=[Transfer(from_=a, to=b, item=FaceUpCard(slot=0))])))
    pass_round(game)  # tick 0 ends; the proposal means not everyone passed
    assert game.state.negotiation_tick == 1
    pass_round(game)  # tick 1 is the last
    assert game.state.phase is Phase.PLANT_RECEIVED
    resolved = [e for e in game.events if e.type is EventType.OFFER_RESOLVED]
    assert resolved[-1].payload["outcome"] == "expired"


def test_accepted_offer_moves_cards_to_be_planted() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    set_hand(game, b, [B.SOY, B.RED])
    to_trading(game, flips=[B.CHILI, B.GREEN])
    soy = game.state.players[b].hand[0]
    ok(
        game.submit(
            a,
            ProposeOffer(
                transfers=[
                    Transfer(from_=a, to=b, item=FaceUpCard(slot=0)),
                ]
            ),
        )
    )
    offer_id = game.state.open_offers[0].id
    ok(
        game.submit(
            b,
            ProposeOffer(
                transfers=[
                    Transfer(from_=b, to=a, item=HandCard(card_id=soy.id)),
                ]
            ),
        )
    )
    # Nobody passed, so tick 1 begins with the active player. They accept b's gift offer.
    while game.awaiting().player != a:
        ok(act(game, Pass()))
    gift = game.state.open_offers[1].id
    ok(game.submit(a, AcceptOffer(offer_id=gift)))
    assert soy in game.state.players[a].received
    assert soy not in game.state.players[b].hand
    assert offer_id in [o.id for o in game.state.open_offers]


def test_offer_must_involve_active_player() -> None:
    game = new_game()
    a, b, c = _seats(game)
    set_hand(game, b, [B.SOY])
    to_trading(game)
    ok(game.submit(a, Pass()))
    soy = game.state.players[b].hand[0]
    rejected(
        game.submit(
            b,
            ProposeOffer(
                transfers=[
                    Transfer(from_=b, to=c, item=HandCard(card_id=soy.id)),
                ]
            ),
        ),
        "ACTIVE_PLAYER_NOT_INVOLVED",
    )


def test_cannot_offer_another_players_hand_card() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    set_hand(game, b, [B.SOY])
    to_trading(game)
    soy = game.state.players[b].hand[0]
    rejected(
        game.submit(
            a,
            ProposeOffer(
                transfers=[
                    Transfer(from_=b, to=a, item=HandCard(card_id=soy.id)),
                ]
            ),
        ),
        "HAND_CARD_NOT_YOURS",
    )


def test_only_active_player_gives_face_up_cards() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    to_trading(game, flips=[B.CHILI, B.GREEN])
    ok(game.submit(a, Pass()))
    rejected(
        game.submit(
            b,
            ProposeOffer(
                transfers=[
                    Transfer(from_=b, to=a, item=FaceUpCard(slot=0)),
                ]
            ),
        ),
        "FACE_UP_NOT_YOURS",
    )
    # Asking the active player for a face-up card is fine.
    ok(
        game.submit(
            b,
            ProposeOffer(
                transfers=[
                    Transfer(from_=a, to=b, item=FaceUpCard(slot=0)),
                ]
            ),
        )
    )


def test_three_participants_rejected_without_multiparty() -> None:
    game = new_game()
    a, b, c = _seats(game)
    set_hand(game, a, [B.WAX, B.SOY, B.RED])
    to_trading(game)  # plants the wax
    hand = game.state.players[a].hand
    rejected(
        game.submit(
            a,
            ProposeOffer(
                transfers=[
                    Transfer(from_=a, to=b, item=HandCard(card_id=hand[0].id)),
                    Transfer(from_=a, to=c, item=HandCard(card_id=hand[1].id)),
                ]
            ),
        ),
        "MULTIPARTY_DISABLED",
    )


def test_reject_and_withdraw_close_offers() -> None:
    game = new_game()
    a, b, c = _seats(game)
    to_trading(game, flips=[B.CHILI, B.GREEN])
    ok(game.submit(a, ProposeOffer(transfers=[Transfer(from_=a, to=b, item=FaceUpCard(slot=0))])))
    ok(game.submit(b, RejectOffer(offer_id=0)))
    assert game.state.open_offers == []
    ok(game.submit(c, ProposeOffer(transfers=[Transfer(from_=a, to=c, item=FaceUpCard(slot=1))])))
    while game.awaiting().player != c:
        ok(act(game, Pass()))
    rejected(game.submit(c, AcceptOffer(offer_id=1)), "NOT_ALLOWED")
    ok(game.submit(c, WithdrawOffer(offer_id=1)))
    assert game.state.open_offers == []


def test_offer_cancelled_if_item_gone_when_accepted() -> None:
    game = new_game()
    a, b, c = _seats(game)
    to_trading(game, flips=[B.CHILI, B.GREEN])
    ok(game.submit(a, ProposeOffer(transfers=[Transfer(from_=a, to=b, item=FaceUpCard(slot=0))])))
    ok(game.submit(b, Pass()))
    ok(game.submit(c, ProposeOffer(transfers=[Transfer(from_=a, to=c, item=FaceUpCard(slot=0))])))
    while game.awaiting().player != a:
        ok(act(game, Pass()))
    ok(game.submit(a, AcceptOffer(offer_id=1)))  # c gets the chili
    ok(act(game, AcceptOffer(offer_id=0)))  # b accepts too late
    last = [e for e in game.events if e.type is EventType.OFFER_RESOLVED][-1]
    assert last.payload["outcome"] == "cancelled"
    assert game.state.players[b].received == []


def test_received_cards_planted_in_seat_order_from_active() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    to_trading(game, flips=[B.CHILI, B.GREEN])
    set_field(game, b, 0, None, 0)
    ok(game.submit(a, ProposeOffer(transfers=[Transfer(from_=a, to=b, item=FaceUpCard(slot=0))])))
    ok(game.submit(b, AcceptOffer(offer_id=0)))
    pass_round(game)
    pass_round(game)
    assert game.state.phase is Phase.PLANT_RECEIVED
    assert game.awaiting().player == a  # the active player kept the green
    rejected(game.submit(a, Pass()), "MUST_PLANT")
    green = game.state.players[a].received[0]
    ok(game.submit(a, PlantCard(card_id=green.id, field=1)))
    assert game.awaiting().player == b
    chili = game.state.players[b].received[0]
    ok(game.submit(b, PlantCard(card_id=chili.id, field=0)))
    # Everyone planted, so the Draw phase ran and the next player's turn began.
    assert phase(game) is Phase.PLANT
    assert game.state.active_player == b


def test_draw_adds_three_cards_to_back_of_hand() -> None:
    game = new_game()
    a = game.state.active_player
    to_trading(game)
    hand_before = list(game.state.players[a].hand)
    pass_round(game)
    me = game.state.players[a]
    plant_all_received(game)
    assert me.hand[: len(hand_before)] == hand_before
    assert len(me.hand) == len(hand_before) + 3


# --- HandBean: asking for a bean type from another player's hand (open question 15) ---


def _bean_offer(game: Game, giver: int, taker: int, bean: B, n: int = 1) -> ProposeOffer:
    return ProposeOffer(
        transfers=[Transfer(from_=giver, to=taker, item=HandBean(bean=bean)) for _ in range(n)]
    )


def test_hand_bean_proposal_does_not_reveal_the_other_hand() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    set_hand(game, b, [B.WAX])  # b has no red
    to_trading(game)
    result = ok(game.submit(a, _bean_offer(game, b, a, B.RED)))
    proposed = next(e for e in result.events if e.type is EventType.OFFER_PROPOSED)
    assert proposed.payload["transfers"][0] == {
        "from": b,
        "to": a,
        "source": "hand_bean",
        "slot": None,
        "bean": "red",
        "card": None,
    }


def test_giver_without_the_bean_cannot_accept() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    set_hand(game, b, [B.WAX])
    to_trading(game)
    ok(game.submit(a, _bean_offer(game, b, a, B.RED)))
    assert AcceptOffer(offer_id=0) not in game.legal_actions(b).actions
    rej = rejected(game.submit(b, AcceptOffer(offer_id=0)), "ITEM_UNAVAILABLE")
    assert rej.message == f"Seat {b} needs 1 red in hand but has 0."
    assert game.events[-1].visibility == [b]  # only the giver learns why


def test_hand_bean_defaults_to_front_most_matching_card() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    hand = list(set_hand(game, b, [B.WAX, B.RED, B.SOY, B.RED]))
    to_trading(game)
    ok(game.submit(a, _bean_offer(game, b, a, B.RED)))
    ok(game.submit(b, AcceptOffer(offer_id=0)))
    assert game.state.players[a].received == [hand[1]]
    assert game.state.players[b].hand == [hand[0], hand[2], hand[3]]


def test_giver_can_name_which_card_to_give() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    hand = list(set_hand(game, b, [B.RED, B.SOY, B.RED]))
    to_trading(game)
    ok(game.submit(a, _bean_offer(game, b, a, B.RED)))
    ok(game.submit(b, AcceptOffer(offer_id=0, card_ids=[hand[2].id])))
    assert game.state.players[a].received == [hand[2]]


def test_named_card_must_match_the_asked_bean() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    hand = list(set_hand(game, b, [B.RED, B.SOY]))
    to_trading(game)
    ok(game.submit(a, _bean_offer(game, b, a, B.RED)))
    rejected(game.submit(b, AcceptOffer(offer_id=0, card_ids=[hand[1].id])), "INVALID_CHOICE")


def test_two_of_a_bean_needs_two_in_hand() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    set_hand(game, b, [B.RED, B.SOY])
    to_trading(game)
    ok(game.submit(a, _bean_offer(game, b, a, B.RED, n=2)))
    rejected(game.submit(b, AcceptOffer(offer_id=0)), "ITEM_UNAVAILABLE")


def test_proposer_asking_for_own_beans_is_checked_up_front() -> None:
    game = new_game()
    a, b, _ = _seats(game)
    set_hand(game, a, [B.WAX, B.SOY])
    to_trading(game)  # plants the wax
    rejected(game.submit(a, _bean_offer(game, a, b, B.RED)), "ITEM_UNAVAILABLE")
    ok(game.submit(a, _bean_offer(game, a, b, B.SOY)))


def test_hand_bean_trade_updates_views() -> None:
    from bohnanza.api.views import build_view

    game = new_game()
    a, b, _ = _seats(game)
    to_trading(game)
    dealt = list(game.state.players[b].hand)  # the real deal, so views know it too
    bean = dealt[-1].bean
    given = next(c for c in dealt if c.bean == bean)  # front-most of that bean
    ok(game.submit(a, _bean_offer(game, b, a, bean)))
    ok(game.submit(b, AcceptOffer(offer_id=0)))
    vb = build_view(game.events, b)
    assert vb.my_hand == [c for c in dealt if c != given]
    va = build_view(game.events, a)
    assert va.seats[b].hand_size == len(dealt) - 1
    assert va.seats[a].received[-1] == given


# --- Pass(still_discussing): keeping the negotiation open -------------------


def test_still_discussing_pass_keeps_trading_open() -> None:
    game = new_game()
    to_trading(game)
    ok(act(game, Pass(still_discussing=True)))  # active player wants to keep talking
    while game.state.negotiation_tick == 0:
        ok(act(game, Pass()))
    # Not everyone passed "ready to end" in tick 0, so tick 1 started.
    assert game.state.phase is Phase.FLIP_AND_TRADE
    pass_round(game)  # now everyone is ready to end
    assert phase(game) is Phase.PLANT_RECEIVED


def test_still_discussing_cannot_go_past_max_ticks() -> None:
    game = new_game(max_ticks=3)
    to_trading(game)
    while phase(game) is Phase.FLIP_AND_TRADE:
        ok(act(game, Pass(still_discussing=True)))
    assert game.state.negotiation_tick == 2  # ticks 0, 1, 2
    assert phase(game) is Phase.PLANT_RECEIVED


def test_default_max_ticks_is_eight() -> None:
    from bohnanza.engine.config import GameConfig

    assert GameConfig().max_ticks == 8


def test_pass_flag_is_omitted_from_logs_when_false() -> None:
    from bohnanza.engine.actions import action_to_json

    assert action_to_json(Pass()) == {"type": "Pass"}
    assert action_to_json(Pass(still_discussing=True)) == {
        "type": "Pass",
        "still_discussing": True,
    }


def test_both_passes_are_legal_while_trading() -> None:
    game = new_game()
    to_trading(game)
    legal = game.legal_actions(game.state.active_player).actions
    assert Pass() in legal
    assert Pass(still_discussing=True) in legal
