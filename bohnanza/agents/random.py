"""Random agent: a smoke-test player and a lower bound.

It picks uniformly among the legal action choices, counting "propose an offer" as one
choice when offers are allowed, and then builds a random concrete offer. Its RNG is
seeded separately from the engine's.
"""

from __future__ import annotations

import random

from bohnanza.agents.base import OutgoingMessage
from bohnanza.api.session import ChatMessageView, Observation
from bohnanza.api.views import PlayerView
from bohnanza.engine.actions import (
    Action,
    FaceUpCard,
    HandBean,
    HandCard,
    Item,
    LegalActions,
    Pass,
    ProposeOffer,
    Transfer,
)
from bohnanza.engine.cards import BeanType


class RandomAgent:
    def __init__(self, seed: int | str, max_items_per_side: int = 2) -> None:
        self.rng = random.Random(str(seed))
        self.max_items = max_items_per_side

    def act(
        self,
        observation: Observation,
        legal_actions: LegalActions,
        new_messages: list[ChatMessageView],
    ) -> tuple[Action, list[OutgoingMessage]]:
        choices: list[Action | None] = list(legal_actions.actions)
        if legal_actions.can_propose_offer:
            choices.append(None)  # stands for "propose a random offer"
        if not choices:
            return Pass(), []
        pick = self.rng.choice(choices)
        if pick is None:
            offer = self._random_offer(observation.view)
            if offer is not None:
                return offer, []
            concrete = list(legal_actions.actions)
            pick = self.rng.choice(concrete) if concrete else Pass()
        return pick, []

    def _random_offer(self, view: PlayerView) -> ProposeOffer | None:
        me, active = view.me, view.active_player
        others = [s for s in range(view.num_players) if s != me]
        partner = self.rng.choice(others) if me == active else active
        face_up: list[Item] = [FaceUpCard(slot=i) for i, c in enumerate(view.face_up) if c]

        giveable: list[Item] = [HandCard(card_id=c.id) for c in view.my_hand]
        # Other players' hand card ids are hidden, so ask for a bean type instead.
        requestable: list[Item] = [HandBean(bean=self.rng.choice(list(BeanType)))]
        if me == active:
            giveable += face_up
        else:
            requestable += face_up

        give = self._sample(giveable)
        get = self._sample(requestable)
        if not give and not get:
            return None
        transfers = [Transfer(from_=me, to=partner, item=i) for i in give]
        transfers += [Transfer(from_=partner, to=me, item=i) for i in get]
        return ProposeOffer(transfers=transfers)

    def _sample(self, items: list[Item]) -> list[Item]:
        k = self.rng.randint(0, min(self.max_items, len(items)))
        return self.rng.sample(items, k)
