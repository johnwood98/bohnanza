"""Bean types, cards, the default deck and the payout table (spec: Card data)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class BeanType(StrEnum):
    WAX = "wax"
    BLUE = "blue"
    CHILI = "chili"
    STINK = "stink"
    GREEN = "green"
    SOY = "soy"
    BLACK_EYED = "black_eyed"
    RED = "red"
    GARDEN = "garden"
    COCOA = "cocoa"


class Card(BaseModel):
    """One physical card. `id` is unique within a game and never changes."""

    model_config = ConfigDict(frozen=True)

    id: int
    bean: BeanType


DEFAULT_CARD_COUNTS: dict[BeanType, int] = {
    BeanType.WAX: 22,
    BeanType.BLUE: 20,
    BeanType.CHILI: 18,
    BeanType.STINK: 16,
    BeanType.GREEN: 14,
    BeanType.SOY: 12,
    BeanType.BLACK_EYED: 10,
    BeanType.RED: 8,
    BeanType.GARDEN: 6,
    BeanType.COCOA: 4,
}

# bean -> {coins: cards needed}. A missing coin value means no harvest pays exactly that.
DEFAULT_PAYOUTS: dict[BeanType, dict[int, int]] = {
    BeanType.WAX: {1: 4, 2: 7, 3: 9, 4: 11},
    BeanType.BLUE: {1: 4, 2: 6, 3: 8, 4: 10},
    BeanType.CHILI: {1: 3, 2: 6, 3: 8, 4: 9},
    BeanType.STINK: {1: 3, 2: 5, 3: 7, 4: 8},
    BeanType.GREEN: {1: 3, 2: 5, 3: 6, 4: 7},
    BeanType.SOY: {1: 2, 2: 4, 3: 6, 4: 7},
    BeanType.BLACK_EYED: {1: 2, 2: 4, 3: 5, 4: 6},
    BeanType.RED: {1: 2, 2: 3, 3: 4, 4: 5},
    BeanType.GARDEN: {2: 2, 3: 3},
    BeanType.COCOA: {1: 2, 3: 3, 4: 4},
}


def build_deck(counts: Mapping[BeanType, int]) -> list[Card]:
    """Build an unshuffled deck. Ids run from 0 in bean-type order."""
    deck: list[Card] = []
    for bean in BeanType:
        for _ in range(counts.get(bean, 0)):
            deck.append(Card(id=len(deck), bean=bean))
    return deck


def coins_for(thresholds: Mapping[int, int], count: int) -> int:
    """Coins paid for harvesting `count` beans: the highest coin value whose threshold is met."""
    return max((coins for coins, needed in thresholds.items() if count >= needed), default=0)
