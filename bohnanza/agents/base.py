"""The agent interface: `act(observation, legal_actions, new_messages) -> (action, [messages])`."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from bohnanza.api.session import ChatMessageView, Observation
from bohnanza.engine.actions import Accepted, Action, LegalActions, Rejection


class OutgoingMessage(BaseModel):
    to: int | Literal["all"]
    text: str


class Agent(Protocol):
    def act(
        self,
        observation: Observation,
        legal_actions: LegalActions,
        new_messages: list[ChatMessageView],
    ) -> tuple[Action, list[OutgoingMessage]]: ...


@runtime_checkable
class ResultAware(Protocol):
    """Optional: agents that want to hear whether their last action was accepted."""

    def on_result(self, result: Accepted | Rejection) -> None: ...
