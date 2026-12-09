"""Greedy heuristic agent: the main non-LLM baseline.

Rules (also written into docs/SPEC.md, "Greedy heuristic"):

Card value, from this player's point of view, for a bean it would have to plant:
  * extends a field already holding that bean: 1.0, plus 0.5 if it reaches the next
    payout threshold
  * starts an empty field: 0.4
  * fits no field (planting it forces a harvest): -1.0
Several incoming cards are valued in order, as if planted one after another.
Giving away a hand card loses 0.8 x its value (it would be planted later). Giving away a
card that fits nothing is therefore a gain.

Harvesting: harvest any field that reached its top payout. When a harvest is forced,
take the legal harvest that pays the most coins now; on a tie, the smaller field.

Plant phase: plant the front card (matching field, else empty field, else harvest first).
Plant the second card only if it extends a field.

Trading, on each slot:
  1. accept the open offer with the best positive net value; otherwise
  2. reject an offer to us whose net value is negative; otherwise
  3. propose at most one new offer per partner per turn (best expected gain first):
     - give away cards that fit none of our fields (unwanted face-up cards if active,
       hand cards otherwise) to a player whose field they extend, asking in return for
       one bean that extends our fields, if that player has no field of it
     - not active: ask the active player for face-up cards that extend our fields
     - ask a player for one bean that extends our fields, if they have no field of it
  4. otherwise pass.

Plant received cards: plant cards that extend fields first, then ones that start a
field, then the rest (harvesting when forced).
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass

from bohnanza.agents.base import OutgoingMessage
from bohnanza.api.session import ChatMessageView, Observation
from bohnanza.api.views import FieldView, OfferView, PlayerView
from bohnanza.engine.actions import (
    AcceptOffer,
    Action,
    FaceUpCard,
    HandBean,
    HandCard,
    Harvest,
    Item,
    LegalActions,
    Pass,
    PlantCard,
    PlantFromHand,
    ProposeOffer,
    RejectOffer,
    Transfer,
)
from bohnanza.engine.cards import BeanType, coins_for
from bohnanza.engine.config import GameConfig
from bohnanza.engine.state import Phase

EXTEND = 1.0
THRESHOLD_BONUS = 0.5
START = 0.4
CLASH = -1.0
GIVE_FACTOR = 0.8


@dataclass
class _Field:
    bean: BeanType | None
    count: int


class Valuer:
    """Values beans against one player's fields, using the public payout table."""

    def __init__(self, payouts: Mapping[BeanType, Mapping[int, int]]) -> None:
        self.payouts = payouts

    def receive(self, beans: list[BeanType], fields: list[FieldView]) -> float:
        sim = [_Field(f.bean, f.count) for f in fields]
        total = 0.0
        for bean in beans:
            match = next((f for f in sim if f.bean == bean), None)
            empty = next((f for f in sim if f.bean is None), None)
            if match is not None:
                total += EXTEND + (THRESHOLD_BONUS if self._hits_threshold(match) else 0.0)
                match.count += 1
            elif empty is not None:
                total += START
                empty.bean, empty.count = bean, 1
            else:
                total += CLASH
                weakest = min(sim, key=lambda f: f.count)
                weakest.bean, weakest.count = bean, 1
        return total

    def give(self, beans: list[BeanType], fields: list[FieldView]) -> float:
        """Value lost by giving these hand cards away (negative means a gain)."""
        return sum(GIVE_FACTOR * self.receive([b], fields) for b in beans)

    def _hits_threshold(self, field: _Field) -> bool:
        assert field.bean is not None
        table = self.payouts.get(field.bean, {})
        return coins_for(table, field.count + 1) > coins_for(table, field.count)

    def coins(self, field: FieldView) -> int:
        if field.bean is None:
            return 0
        return coins_for(self.payouts.get(field.bean, {}), field.count)

    def at_top(self, field: FieldView) -> bool:
        if field.bean is None:
            return False
        table = self.payouts.get(field.bean, {})
        return bool(table) and field.count >= max(table.values())


class HeuristicAgent:
    def __init__(self, seed: int | str = 0) -> None:
        self.rng = random.Random(str(seed))  # only for tie-breaks between equal offers
        self._proposed: set[tuple[int, int]] = set()  # (turn, partner)

    # ---------------------------------------------------------------- entry

    def act(
        self,
        observation: Observation,
        legal_actions: LegalActions,
        new_messages: list[ChatMessageView],
    ) -> tuple[Action, list[OutgoingMessage]]:
        view = observation.view
        legal = legal_actions.actions
        valuer = Valuer((view.config or GameConfig()).payouts)
        me = view.seats[view.me]

        # Harvest any field that reached its top payout (a free action).
        for action in legal:
            if isinstance(action, Harvest) and valuer.at_top(me.fields[action.field]):
                return action, []

        if view.phase is Phase.PLANT:
            return self._plant_phase(view, legal, valuer), []
        if view.phase is Phase.PLANT_RECEIVED:
            return self._plant_received(view, legal, valuer), []
        if view.phase is Phase.FLIP_AND_TRADE:
            return self._trade(view, legal_actions, valuer), []
        return (legal[0] if legal else Pass()), []

    # ------------------------------------------------------------- planting

    def _plant_phase(self, view: PlayerView, legal: list[Action], valuer: Valuer) -> Action:
        plants = [a for a in legal if isinstance(a, PlantFromHand)]
        fields = view.seats[view.me].fields
        if Pass() in legal:  # the first card is planted; the second is optional
            front = view.my_hand[0] if view.my_hand else None
            extends = [p for p in plants if front and fields[p.field].bean == front.bean]
            return extends[0] if extends else Pass()
        if plants:
            return self._best_field(plants, fields)
        return self._forced_harvest(legal, view, valuer)

    def _plant_received(self, view: PlayerView, legal: list[Action], valuer: Valuer) -> Action:
        fields = view.seats[view.me].fields
        plants = [a for a in legal if isinstance(a, PlantCard)]
        if not plants:
            return self._forced_harvest(legal, view, valuer)
        received = {c.id: c for c in view.seats[view.me].received}

        def rank(p: PlantCard) -> tuple[int, int]:
            bean = received[p.card_id].bean
            extends = fields[p.field].bean == bean
            return (0 if extends else 1, p.field)

        return min(plants, key=rank)

    def _best_field(self, plants: list[PlantFromHand], fields: list[FieldView]) -> Action:
        # Prefer a field that already holds beans (it must match), else an empty one.
        return max(plants, key=lambda p: (fields[p.field].count, -p.field))

    def _forced_harvest(self, legal: list[Action], view: PlayerView, valuer: Valuer) -> Action:
        harvests = [a for a in legal if isinstance(a, Harvest)]
        if not harvests:
            return legal[0] if legal else Pass()
        fields = view.seats[view.me].fields
        return max(
            harvests,
            key=lambda h: (valuer.coins(fields[h.field]), -fields[h.field].count, -h.field),
        )

    # -------------------------------------------------------------- trading

    def offer_value(self, offer: OfferView, view: PlayerView, valuer: Valuer) -> float:
        """Net value of an offer to this player: what it receives minus what it gives."""
        me = view.me
        fields = view.seats[me].fields
        hand = list(view.my_hand)
        received: list[BeanType] = []
        given_hand: list[BeanType] = []
        given_face_up: list[BeanType] = []
        for t in offer.transfers:
            bean = BeanType(t["bean"] if t["source"] == "hand_bean" else t["card"]["bean"])
            if t["to"] == me:
                received.append(bean)
            elif t["from"] == me:
                if t["source"] == "face_up":
                    given_face_up.append(bean)
                else:
                    if t["source"] == "hand_bean":
                        card = next((c for c in hand if c.bean == bean), None)
                        if card is None:
                            return float("-inf")
                        hand.remove(card)
                    given_hand.append(bean)
        # Face-up cards the active player keeps must be planted too, so giving one away
        # saves its (possibly negative) planting value.
        kept = [c.bean for c in view.face_up if c is not None]
        value = valuer.receive(received, fields)
        if given_face_up:
            remaining = list(kept)
            for b in given_face_up:
                if b not in remaining:
                    return float("-inf")  # stale: that face-up card is already gone
                remaining.remove(b)
            value += valuer.receive(remaining, fields) - valuer.receive(kept, fields)
        value -= valuer.give(given_hand, fields)
        return value

    def _trade(self, view: PlayerView, legal_actions: LegalActions, valuer: Valuer) -> Action:
        legal = legal_actions.actions
        offers = {o.offer_id: o for o in view.open_offers}
        accepts = [a for a in legal if isinstance(a, AcceptOffer)]
        if accepts:
            scored = [(self.offer_value(offers[a.offer_id], view, valuer), a) for a in accepts]
            best_value, best = max(scored, key=lambda pair: (pair[0], -pair[1].offer_id))
            if best_value > 0:
                return best
        rejects = [a for a in legal if isinstance(a, RejectOffer)]
        for reject in rejects:
            if self.offer_value(offers[reject.offer_id], view, valuer) < 0:
                return reject
        if legal_actions.can_propose_offer:
            proposal = self._propose(view, valuer)
            if proposal is not None:
                return proposal
        return Pass()

    def _propose(self, view: PlayerView, valuer: Valuer) -> ProposeOffer | None:
        me, active = view.me, view.active_player
        my_fields = view.seats[me].fields
        partners = [s for s in range(view.num_players) if s != me] if me == active else [active]
        partners = [p for p in partners if (view.turn, p) not in self._proposed]
        if not partners:
            return None
        wanted = [f.bean for f in my_fields if f.bean is not None]

        candidates: list[tuple[float, int, list[Transfer]]] = []
        for partner in partners:
            their_fields = view.seats[partner].fields
            their_beans = {f.bean for f in their_fields if f.bean is not None}

            # Junk we hold: face-up cards (if active) or hand cards that fit none of our
            # fields, but extend one of the partner's.
            junk: list[tuple[Item, BeanType]] = []
            if me == active:
                for slot, card in enumerate(view.face_up):
                    if card and valuer.receive([card.bean], my_fields) < 0:
                        junk.append((FaceUpCard(slot=slot), card.bean))
            for card in view.my_hand:
                if valuer.receive([card.bean], my_fields) < 0:
                    junk.append((HandCard(card_id=card.id), card.bean))
            gifts = [(item, bean) for item, bean in junk if bean in their_beans][:2]

            asks: list[tuple[Item, BeanType]] = []
            if me != active:
                for slot, card in enumerate(view.face_up):
                    if card and card.bean in wanted:
                        asks.append((FaceUpCard(slot=slot), card.bean))
            if not asks:
                asks += [(HandBean(bean=b), b) for b in wanted if b not in their_beans][:1]

            if not gifts and not asks:
                continue
            transfers = [Transfer(from_=me, to=partner, item=i) for i, _ in gifts]
            transfers += [Transfer(from_=partner, to=me, item=i) for i, _ in asks]
            gain = valuer.receive([b for _, b in asks], my_fields)
            gain -= sum(GIVE_FACTOR * valuer.receive([b], my_fields) for _, b in gifts)
            # Will they likely accept? Gifts extend their fields; asks are beans they
            # don't plant. Order by our gain, then how much we give them.
            candidates.append((gain + 0.1 * len(gifts), partner, transfers))

        if not candidates:
            return None
        gain, partner, transfers = max(candidates, key=lambda c: (c[0], -c[1]))
        if gain <= 0:
            return None
        self._proposed.add((view.turn, partner))
        return ProposeOffer(transfers=transfers)
