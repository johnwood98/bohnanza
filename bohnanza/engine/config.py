"""GameConfig: every mode and variant is a flag or value here, never a separate code path."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bohnanza.engine.cards import DEFAULT_CARD_COUNTS, DEFAULT_PAYOUTS, BeanType

FIELDS_PER_PLAYER = 2  # spec: every player has exactly 2 fields, in every mode
FLIP_COUNT = 2
DRAW_COUNT = 3
PLANT_PHASE_MAX = 2  # must plant the first card, may plant the second


class GameConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    num_players: int = Field(default=4, ge=4, le=5)
    hand_size: int = Field(default=5, ge=1)
    card_counts: dict[BeanType, int] = Field(default_factory=lambda: dict(DEFAULT_CARD_COUNTS))
    payouts: dict[BeanType, dict[int, int]] = Field(
        default_factory=lambda: {bean: dict(table) for bean, table in DEFAULT_PAYOUTS.items()}
    )
    max_exhaustions: int = Field(default=3, ge=1)
    max_ticks: int = Field(default=5, ge=1)

    # Mode flags (spec: Game modes). Milestone 1 implements mode 1 only.
    options_enabled: bool = False
    options_enforced: bool | None = None
    breach_announced: bool | None = None
    multiparty_trades: bool = False

    @model_validator(mode="after")
    def _check(self) -> GameConfig:
        if self.options_enabled:
            raise ValueError(
                "options (modes 2-4) are not implemented yet; they arrive in milestone 4"
            )
        if self.multiparty_trades:
            raise ValueError("multiparty trades are not implemented yet")
        for bean, count in self.card_counts.items():
            if count < 0:
                raise ValueError(f"card count for {bean} is negative")
            if count > 0 and bean not in self.payouts:
                raise ValueError(f"no payout table for {bean}")
        total = sum(self.card_counts.values())
        if total <= self.num_players * self.hand_size + FLIP_COUNT:
            raise ValueError("deck is too small to deal the starting hands")
        return self

    @property
    def total_cards(self) -> int:
        return sum(self.card_counts.values())
