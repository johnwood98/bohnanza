"""Actions players submit, and the structured results the engine returns."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    model_serializer,
)

from bohnanza.engine.cards import BeanType
from bohnanza.engine.events import Event

_ACTION_CONFIG = ConfigDict(frozen=True, extra="forbid")


# --- Trade items -------------------------------------------------------------


class HandCard(BaseModel):
    model_config = _ACTION_CONFIG
    kind: Literal["hand_card"] = "hand_card"
    card_id: int


class FaceUpCard(BaseModel):
    model_config = _ACTION_CONFIG
    kind: Literal["face_up_card"] = "face_up_card"
    slot: int


class HandBean(BaseModel):
    """One bean of this type from the giver's hand (open question 15).

    Proposing it never looks at the giver's hand. The card is chosen when the trade
    executes: one the giver named in `AcceptOffer.card_ids`, else the matching card
    nearest the front of their hand.
    """

    model_config = _ACTION_CONFIG
    kind: Literal["hand_bean"] = "hand_bean"
    bean: BeanType


Item = Annotated[HandCard | HandBean | FaceUpCard, Field(discriminator="kind")]


class Transfer(BaseModel):
    """`{from, to, item}`. `from` is a Python keyword, so the attribute is `from_`."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
    )

    from_: int = Field(alias="from")
    to: int
    item: Item


# --- Actions -----------------------------------------------------------------


class PlantFromHand(BaseModel):
    model_config = _ACTION_CONFIG
    type: Literal["PlantFromHand"] = "PlantFromHand"
    field: int


class PlantCard(BaseModel):
    model_config = _ACTION_CONFIG
    type: Literal["PlantCard"] = "PlantCard"
    card_id: int
    field: int


class Harvest(BaseModel):
    model_config = _ACTION_CONFIG
    type: Literal["Harvest"] = "Harvest"
    field: int


class ProposeOffer(BaseModel):
    model_config = _ACTION_CONFIG
    type: Literal["ProposeOffer"] = "ProposeOffer"
    transfers: list[Transfer]


class AcceptOffer(BaseModel):
    """`card_ids` optionally names which of your hand cards to give for `HandBean` items
    you are giving. Unnamed ones default to the matching card nearest the front."""

    model_config = _ACTION_CONFIG
    type: Literal["AcceptOffer"] = "AcceptOffer"
    offer_id: int
    card_ids: list[int] = Field(default_factory=list)


class RejectOffer(BaseModel):
    model_config = _ACTION_CONFIG
    type: Literal["RejectOffer"] = "RejectOffer"
    offer_id: int


class WithdrawOffer(BaseModel):
    model_config = _ACTION_CONFIG
    type: Literal["WithdrawOffer"] = "WithdrawOffer"
    offer_id: int


class Pass(BaseModel):
    """No game move. During trading, `still_discussing=True` means "nothing from me right
    now, but keep the negotiation going": trading ends only when everyone passes with it
    false in the same tick. Outside trading the flag has no effect."""

    model_config = _ACTION_CONFIG
    type: Literal["Pass"] = "Pass"
    still_discussing: bool = False

    @model_serializer(mode="wrap")
    def _omit_default_flag(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Keep logs compact and older logs (written before the flag existed) replayable.
        data: dict[str, Any] = handler(self)
        if not self.still_discussing:
            data.pop("still_discussing", None)
        return data


Action = Annotated[
    PlantFromHand
    | PlantCard
    | Harvest
    | ProposeOffer
    | AcceptOffer
    | RejectOffer
    | WithdrawOffer
    | Pass,
    Field(discriminator="type"),
]

ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


def action_to_json(action: Action) -> dict[str, object]:
    dumped: dict[str, object] = ACTION_ADAPTER.dump_python(action, mode="json", by_alias=True)
    return dumped


# --- Results -----------------------------------------------------------------


class LegalActions(BaseModel):
    """What a player may do now.

    `actions` lists every concrete legal action. Offers can't be listed in full, so
    `can_propose_offer` says only whether a `ProposeOffer` is allowed.
    """

    actions: list[Action] = Field(default_factory=list)
    can_propose_offer: bool = False


class Accepted(BaseModel):
    ok: Literal[True] = True
    events: list[Event]


class Rejection(BaseModel):
    ok: Literal[False] = False
    code: str
    message: str
    legal_actions: LegalActions


Result = Accepted | Rejection
