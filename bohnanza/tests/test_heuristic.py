"""Greedy heuristic: valuation, decisions in set positions, and strength vs random."""

from __future__ import annotations

from typing import Any

from bohnanza.agents.heuristic import HeuristicAgent, Valuer
from bohnanza.agents.random import RandomAgent
from bohnanza.api.session import Observation
from bohnanza.api.views import FieldView, OfferView, PlayerView, SeatView
from bohnanza.engine.actions import (
    AcceptOffer,
    Action,
    FaceUpCard,
    HandBean,
    Harvest,
    LegalActions,
    Pass,
    PlantFromHand,
    ProposeOffer,
    RejectOffer,
)
from bohnanza.engine.cards import DEFAULT_PAYOUTS, BeanType, Card
from bohnanza.engine.config import GameConfig
from bohnanza.engine.rules import Awaiting
from bohnanza.engine.state import Phase
from bohnanza.runner.game_runner import GameRunner

B = BeanType
V = Valuer(DEFAULT_PAYOUTS)


def fields(*spec: tuple[B | None, int]) -> list[FieldView]:
    return [FieldView(bean=b, count=n) for b, n in spec]


def observe(
    phase: Phase,
    my_fields: list[FieldView],
    hand: list[B] | None = None,
    *,
    me: int = 0,
    active: int = 0,
    face_up: list[B | None] | None = None,
    other_fields: list[FieldView] | None = None,
    offers: list[OfferView] | None = None,
) -> Observation:
    seats = [SeatView(seat=i) for i in range(4)]
    seats[me].fields = my_fields
    if other_fields is not None:
        seats[1 if me == 0 else 0].fields = other_fields
    view = PlayerView(
        me=me,
        config=GameConfig(),
        num_players=4,
        active_player=active,
        turn=3,
        phase=phase,
        my_hand=[Card(id=100 + i, bean=b) for i, b in enumerate(hand or [])],
        seats=seats,
        face_up=[Card(id=200 + i, bean=b) if b else None for i, b in enumerate(face_up or [])]
        + [None] * (2 - len(face_up or [])),
        open_offers=offers or [],
    )
    awaiting = Awaiting(
        player=me, phase=phase, kind="trade", active_player=active, turn=3, negotiation_tick=0
    )
    return Observation(view=view, awaiting=awaiting)


def decide(obs: Observation, legal: list[Action], can_offer: bool = False) -> Action:
    action, msgs = HeuristicAgent(0).act(
        obs, LegalActions(actions=legal, can_propose_offer=can_offer), []
    )
    assert msgs == []
    return action


# --------------------------------------------------------------- valuation


def test_extending_a_field_beats_starting_one_beats_clashing() -> None:
    f = fields((B.RED, 1), (None, 0))
    assert V.receive([B.RED], f) > V.receive([B.SOY], f) > 0
    full = fields((B.RED, 1), (B.BLUE, 1))
    assert V.receive([B.SOY], full) < 0


def test_reaching_a_payout_threshold_earns_a_bonus() -> None:
    # Red pays 1 coin at 2 cards: the second red reaches it.
    assert V.receive([B.RED], fields((B.RED, 1), (None, 0))) == 1.5
    assert V.receive([B.WAX], fields((B.WAX, 1), (None, 0))) == 1.0


def test_giving_away_a_clashing_card_is_a_gain() -> None:
    full = fields((B.RED, 1), (B.BLUE, 1))
    assert V.give([B.SOY], full) < 0
    assert V.give([B.RED], full) > 0


# --------------------------------------------------------------- decisions


def test_harvests_a_field_at_its_top_payout() -> None:
    obs = observe(Phase.PLANT, fields((B.RED, 5), (None, 0)), [B.SOY])
    legal: list[Action] = [Harvest(field=0), PlantFromHand(field=1)]
    assert decide(obs, legal) == Harvest(field=0)


def test_plants_front_card_on_matching_field() -> None:
    obs = observe(Phase.PLANT, fields((None, 0), (B.RED, 2)), [B.RED, B.SOY])
    legal: list[Action] = [PlantFromHand(field=0), PlantFromHand(field=1), Harvest(field=1)]
    assert decide(obs, legal) == PlantFromHand(field=1)


def test_second_card_planted_only_if_it_extends() -> None:
    obs = observe(Phase.PLANT, fields((B.RED, 3), (None, 0)), [B.SOY])
    legal: list[Action] = [PlantFromHand(field=1), Pass()]
    assert decide(obs, legal) == Pass()
    obs = observe(Phase.PLANT, fields((B.RED, 3), (None, 0)), [B.RED])
    legal = [PlantFromHand(field=0), PlantFromHand(field=1), Pass()]
    assert decide(obs, legal) == PlantFromHand(field=0)


def test_forced_harvest_takes_the_most_coins() -> None:
    # Front card fits nowhere. Chili x3 pays 1 coin; wax x2 pays nothing.
    obs = observe(Phase.PLANT, fields((B.CHILI, 3), (B.WAX, 2)), [B.SOY])
    legal: list[Action] = [Harvest(field=0), Harvest(field=1)]
    assert decide(obs, legal) == Harvest(field=0)


def _offer(offer_id: int, transfers: list[dict[str, Any]], proposer: int = 1) -> OfferView:
    return OfferView(offer_id=offer_id, proposer=proposer, participants=[0, 1], transfers=transfers)


def _card_t(frm: int, to: int, bean: B, source: str = "hand") -> dict[str, Any]:
    return {
        "from": frm,
        "to": to,
        "source": source,
        "slot": None,
        "card": {"id": 999, "bean": bean.value},
    }


def test_accepts_a_gift_that_extends_a_field() -> None:
    offer = _offer(0, [_card_t(1, 0, B.RED)])
    obs = observe(Phase.FLIP_AND_TRADE, fields((B.RED, 2), (B.BLUE, 1)), [], offers=[offer])
    legal: list[Action] = [AcceptOffer(offer_id=0), RejectOffer(offer_id=0), Pass()]
    assert decide(obs, legal) == AcceptOffer(offer_id=0)


def test_rejects_a_gift_that_forces_a_harvest() -> None:
    offer = _offer(0, [_card_t(1, 0, B.SOY)])
    obs = observe(Phase.FLIP_AND_TRADE, fields((B.RED, 2), (B.BLUE, 1)), [], offers=[offer])
    legal: list[Action] = [AcceptOffer(offer_id=0), RejectOffer(offer_id=0), Pass()]
    assert decide(obs, legal) == RejectOffer(offer_id=0)


def test_gives_away_a_hand_bean_it_cannot_plant() -> None:
    ask = {"from": 0, "to": 1, "source": "hand_bean", "slot": None, "bean": "soy", "card": None}
    offer = _offer(0, [ask])
    obs = observe(Phase.FLIP_AND_TRADE, fields((B.RED, 2), (B.BLUE, 1)), [B.SOY], offers=[offer])
    legal: list[Action] = [AcceptOffer(offer_id=0), RejectOffer(offer_id=0), Pass()]
    assert decide(obs, legal) == AcceptOffer(offer_id=0)


def test_active_player_offers_unwanted_face_up_card_to_a_player_who_wants_it() -> None:
    obs = observe(
        Phase.FLIP_AND_TRADE,
        fields((B.RED, 2), (B.BLUE, 1)),
        [],
        face_up=[B.SOY, B.RED],
        other_fields=fields((B.SOY, 2), (None, 0)),
    )
    action = decide(obs, [Pass()], can_offer=True)
    assert isinstance(action, ProposeOffer)
    gives = [t for t in action.transfers if t.from_ == 0]
    assert [t.to for t in gives] == [1]
    assert gives[0].item == FaceUpCard(slot=0)
    asks = [t for t in action.transfers if t.to == 0]
    assert all(isinstance(t.item, HandBean) for t in asks)


def test_proposes_at_most_once_per_partner_per_turn() -> None:
    agent = HeuristicAgent(0)
    obs = observe(
        Phase.FLIP_AND_TRADE,
        fields((B.RED, 2), (B.BLUE, 1)),
        [],
        me=2,
        active=0,
        face_up=[B.RED, None],
    )
    legal = LegalActions(actions=[Pass()], can_propose_offer=True)
    first, _ = agent.act(obs, legal, [])
    assert isinstance(first, ProposeOffer)
    second, _ = agent.act(obs, legal, [])
    assert second == Pass()


# ----------------------------------------------------------------- strength


def test_heuristic_clearly_beats_random() -> None:
    wins = 0
    for seed in range(8):
        seat = seed % 4
        agents = [
            HeuristicAgent(seed) if i == seat else RandomAgent(f"{seed}:{i}") for i in range(4)
        ]
        result = GameRunner(agents).run(seed).game.state.result
        assert result is not None
        wins += result.winner == seat
    assert wins >= 7
