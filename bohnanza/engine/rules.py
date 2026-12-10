"""The rules engine: validates actions, changes state, and writes events.

Pure and deterministic: the seed, the config and the ordered inputs (actions and chat)
fix the whole game. No I/O, no clock, no randomness except `random.Random` seeded from
the game seed. A player's mistake never raises; it returns a `Rejection`.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from bohnanza.engine.actions import (
    ACTION_ADAPTER,
    Accepted,
    AcceptOffer,
    Action,
    FaceUpCard,
    HandBean,
    HandCard,
    Harvest,
    LegalActions,
    Pass,
    PlantCard,
    PlantFromHand,
    ProposeOffer,
    Rejection,
    RejectOffer,
    Result,
    Transfer,
    WithdrawOffer,
    action_to_json,
)
from bohnanza.engine.cards import Card, build_deck, coins_for
from bohnanza.engine.config import DRAW_COUNT, FLIP_COUNT, PLANT_PHASE_MAX, GameConfig
from bohnanza.engine.events import PUBLIC, Event, EventType, Visibility
from bohnanza.engine.state import (
    BeanField,
    GameResult,
    GameState,
    Offer,
    Phase,
    PlayerState,
)


class Awaiting(BaseModel):
    """Whose decision is pending, and of what kind. Public information."""

    player: int | None
    phase: Phase
    kind: Literal["plant", "trade", "plant_received", "none"]
    active_player: int
    turn: int
    negotiation_tick: int


class _Reject(Exception):
    """Internal control flow only: carries a rejection out of validation. Never escapes."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _card_json(card: Card) -> dict[str, Any]:
    return {"id": card.id, "bean": card.bean.value}


class Game:
    """One game. Holds the full `GameState` and the append-only event log."""

    def __init__(self, state: GameState, events: list[Event] | None = None) -> None:
        self.state = state
        self.events: list[Event] = events if events is not None else []

    # ------------------------------------------------------------------ setup

    @classmethod
    def new(cls, seed: int, config: GameConfig | None = None) -> Game:
        config = config or GameConfig()
        deck = build_deck(config.card_counts)
        _rng(seed, "deck").shuffle(deck)
        first = _rng(seed, "first_player").randrange(config.num_players)
        state = GameState(
            config=config,
            seed=seed,
            deck=deck,
            players=[PlayerState() for _ in range(config.num_players)],
            first_player=first,
            active_player=first,
        )
        game = cls(state)
        game._emit(
            EventType.GAME_STARTED,
            None,
            {
                "num_players": config.num_players,
                "first_player": first,
                "deck_size": len(deck),
                "config": config.model_dump(mode="json"),
            },
        )
        for offset in range(config.num_players):
            seat = (first + offset) % config.num_players
            drawn = game._draw_cards(config.hand_size)
            state.players[seat].hand.extend(drawn)
            game._emit_draw(seat, drawn, reason="deal")
        game._start_plant_phase()
        return game

    # ------------------------------------------------------------- queries

    @property
    def num_players(self) -> int:
        return self.state.config.num_players

    @property
    def is_over(self) -> bool:
        return self.state.phase is Phase.GAME_OVER

    def awaiting(self) -> Awaiting:
        s = self.state
        player: int | None
        kind: Literal["plant", "trade", "plant_received", "none"]
        if s.phase is Phase.PLANT:
            player, kind = s.active_player, "plant"
        elif s.phase is Phase.FLIP_AND_TRADE:
            player, kind = self._trade_slot_player(), "trade"
        elif s.phase is Phase.PLANT_RECEIVED:
            player, kind = self._next_receiver(), "plant_received"
        else:
            player, kind = None, "none"
        return Awaiting(
            player=player,
            phase=s.phase,
            kind=kind,
            active_player=s.active_player,
            turn=s.turn,
            negotiation_tick=s.negotiation_tick,
        )

    def legal_actions(self, player: int) -> LegalActions:
        s = self.state
        if self.is_over or not 0 <= player < self.num_players:
            return LegalActions()
        if self.awaiting().player != player:
            return LegalActions()
        me = s.players[player]
        actions: list[Action] = [Harvest(field=f) for f in self._harvestable_fields(player)]
        can_offer = False
        if s.phase is Phase.PLANT:
            if me.hand:
                card = me.hand[0]
                actions += [
                    PlantFromHand(field=f) for f in range(len(me.fields)) if _fits(me, f, card)
                ]
            if s.plants_this_turn >= 1:
                actions.append(Pass())
        elif s.phase is Phase.FLIP_AND_TRADE:
            for offer in s.open_offers:
                if offer.proposer == player:
                    actions.append(WithdrawOffer(offer_id=offer.id))
                elif player in offer.participants and player not in offer.accepted_by:
                    if self._accept_problem(player, offer, []) is None:
                        actions.append(AcceptOffer(offer_id=offer.id))
                    actions.append(RejectOffer(offer_id=offer.id))
            actions.append(Pass())
            actions.append(Pass(still_discussing=True))
            has_face_up = any(c is not None for c in s.face_up)
            can_offer = bool(me.hand) or has_face_up
        elif s.phase is Phase.PLANT_RECEIVED:
            for card in me.received:
                actions += [
                    PlantCard(card_id=card.id, field=f)
                    for f in range(len(me.fields))
                    if _fits(me, f, card)
                ]
        return LegalActions(actions=actions, can_propose_offer=can_offer)

    # ------------------------------------------------------------- inputs

    def submit(self, player: int, raw: Action | Mapping[str, Any]) -> Result:
        """Apply one action from `player`. Logs it either way."""
        start = len(self.events)
        raw_json: Any
        try:
            if isinstance(raw, Mapping):
                raw_json = dict(raw)
                action = ACTION_ADAPTER.validate_python(raw_json)
            else:
                action = raw
                raw_json = action_to_json(action)
            self._check_actor(player, action)
            self._validate(player, action)
        except ValidationError as exc:
            return self._reject(player, raw_json, "INVALID_ACTION", _summarize(exc))
        except _Reject as rej:
            return self._reject(player, raw_json, rej.code, rej.message)

        self._emit(EventType.ACTION_ACCEPTED, player, {"action": action_to_json(action)})
        self._apply(player, action)
        return Accepted(events=self.events[start:])

    def chat(self, sender: int, to: int | Literal["all"], text: str) -> Result:
        """Record a chat message. Never changes game state, only the log."""
        start = len(self.events)
        if not 0 <= sender < self.num_players:
            return Rejection(
                code="INVALID_PLAYER",
                message=f"Seat {sender} is not in this game.",
                legal_actions=LegalActions(),
            )
        if to != "all" and (not isinstance(to, int) or not 0 <= to < self.num_players):
            return Rejection(
                code="INVALID_RECIPIENT",
                message=f"'to' must be a seat from 0 to {self.num_players - 1}, or \"all\".",
                legal_actions=self.legal_actions(sender),
            )
        visibility: Visibility = PUBLIC if to == "all" else sorted({sender, to})
        self._emit(
            EventType.CHAT_MESSAGE,
            sender,
            {"to": to, "text": text},
            visibility,
        )
        return Accepted(events=self.events[start:])

    # --------------------------------------------------------- validation

    def _check_actor(self, player: int, action: Action) -> None:
        if not 0 <= player < self.num_players:
            raise _Reject("INVALID_PLAYER", f"Seat {player} is not in this game.")
        if self.is_over:
            raise _Reject("GAME_OVER", "The game is over.")
        waiting_on = self.awaiting().player
        if waiting_on != player:
            raise _Reject(
                "NOT_YOUR_TURN",
                f"The engine is waiting on seat {waiting_on} ({self.state.phase.value}).",
            )

    def _validate(self, player: int, action: Action) -> None:
        s = self.state
        me = s.players[player]
        match action:
            case Harvest(field=f):
                self._check_field_index(player, f)
                self._check_harvest(player, f)
            case PlantFromHand(field=f):
                self._require_phase(Phase.PLANT, action)
                if not me.hand:
                    raise _Reject("EMPTY_HAND", "Your hand is empty.")
                self._check_field_index(player, f)
                self._check_fits(player, f, me.hand[0])
            case PlantCard(card_id=cid, field=f):
                self._require_phase(Phase.PLANT_RECEIVED, action)
                card = next((c for c in me.received if c.id == cid), None)
                if card is None:
                    raise _Reject(
                        "UNKNOWN_CARD", f"Card {cid} is not among the cards you have to plant."
                    )
                self._check_field_index(player, f)
                self._check_fits(player, f, card)
            case Pass():
                if s.phase is Phase.PLANT and s.plants_this_turn == 0:
                    raise _Reject("MUST_PLANT", "You must plant the first card in your hand.")
                if s.phase is Phase.PLANT_RECEIVED:
                    raise _Reject(
                        "MUST_PLANT", "You must plant every card you received before passing."
                    )
            case ProposeOffer(transfers=transfers):
                self._require_phase(Phase.FLIP_AND_TRADE, action)
                self._check_offer(player, transfers)
            case AcceptOffer(offer_id=oid) | RejectOffer(offer_id=oid):
                self._require_phase(Phase.FLIP_AND_TRADE, action)
                offer = self._find_offer(oid)
                if player == offer.proposer:
                    raise _Reject("NOT_ALLOWED", "You proposed this offer; withdraw it instead.")
                if player not in offer.participants:
                    raise _Reject("NOT_PARTICIPANT", f"You are not part of offer {oid}.")
                if player in offer.accepted_by:
                    raise _Reject("ALREADY_ACCEPTED", f"You already accepted offer {oid}.")
                if isinstance(action, AcceptOffer):
                    problem = self._accept_problem(player, offer, action.card_ids)
                    if problem is not None:
                        raise _Reject(*problem)
            case WithdrawOffer(offer_id=oid):
                self._require_phase(Phase.FLIP_AND_TRADE, action)
                if self._find_offer(oid).proposer != player:
                    raise _Reject("NOT_ALLOWED", "Only the proposer can withdraw an offer.")

    def _require_phase(self, phase: Phase, action: Action) -> None:
        if self.state.phase is not phase:
            raise _Reject(
                "WRONG_PHASE",
                f"{action.type} is only allowed in the {phase.value} phase; "
                f"it is now {self.state.phase.value}.",
            )

    def _check_field_index(self, player: int, field: int) -> None:
        n = len(self.state.players[player].fields)
        if not 0 <= field < n:
            raise _Reject("INVALID_FIELD", f"Field must be between 0 and {n - 1}.")

    def _check_fits(self, player: int, field: int, card: Card) -> None:
        me = self.state.players[player]
        if _fits(me, field, card):
            return
        held = me.fields[field].bean
        hint = (
            " No field can take it, so harvest a field first."
            if not any(_fits(me, f, card) for f in range(len(me.fields)))
            else ""
        )
        raise _Reject(
            "ILLEGAL_FIELD",
            f"Field {field} holds {held}; a {card.bean.value} bean needs an empty field "
            f"or one holding {card.bean.value}.{hint}",
        )

    def _check_harvest(self, player: int, field: int) -> None:
        fields = self.state.players[player].fields
        target = fields[field]
        if target.count == 0:
            raise _Reject("EMPTY_FIELD", f"Field {field} is empty.")
        if target.count == 1:
            for other_idx, other in enumerate(fields):
                if other_idx != field and other.count > 1:
                    raise _Reject(
                        "BEAN_PROTECTION",
                        f"Field {field} has 1 bean while field {other_idx} has "
                        f"{other.count}, so field {field} is protected. "
                        f"Harvest field {other_idx} instead.",
                    )

    def _harvestable_fields(self, player: int) -> list[int]:
        out = []
        for f in range(len(self.state.players[player].fields)):
            try:
                self._check_harvest(player, f)
            except _Reject:
                continue
            out.append(f)
        return out

    def _check_offer(self, proposer: int, transfers: list[Transfer]) -> None:
        s = self.state
        n = self.num_players
        if not transfers:
            raise _Reject("EMPTY_OFFER", "An offer needs at least one transfer.")
        for t in transfers:
            if not (0 <= t.from_ < n and 0 <= t.to < n):
                raise _Reject("INVALID_TRANSFER", f"Seats must be between 0 and {n - 1}.")
            if t.from_ == t.to:
                raise _Reject("INVALID_TRANSFER", "A transfer can't go to the same player.")
        participants = sorted({p for t in transfers for p in (t.from_, t.to)})
        if proposer not in participants:
            raise _Reject("NOT_PARTICIPANT", "You can only propose offers you take part in.")
        if s.active_player not in participants:
            raise _Reject(
                "ACTIVE_PLAYER_NOT_INVOLVED",
                f"Every trade must involve the active player (seat {s.active_player}).",
            )
        if not s.config.multiparty_trades and len(participants) != 2:
            raise _Reject("MULTIPARTY_DISABLED", "An offer must have exactly two participants.")
        if not _connected(participants, transfers):
            raise _Reject("TRADE_NOT_CONNECTED", "All participants in an offer must be connected.")
        seen: set[tuple[str, int]] = set()
        for t in transfers:
            if isinstance(t.item, HandBean):
                continue  # may repeat; settled when the trade executes
            match t.item:
                case HandCard(card_id=cid):
                    key = ("hand", cid)
                    if t.from_ != proposer:
                        # Open question 15: naming another player's hand card would
                        # leak hidden information, so only your own hand is allowed.
                        raise _Reject(
                            "HAND_CARD_NOT_YOURS",
                            "You can only offer cards from your own hand.",
                        )
                case FaceUpCard(slot=slot):
                    key = ("face_up", slot)
                    if t.from_ != s.active_player:
                        raise _Reject(
                            "FACE_UP_NOT_YOURS", "Only the active player can give face-up cards."
                        )
            if key in seen:
                raise _Reject("DUPLICATE_ITEM", "The same item appears twice in this offer.")
            seen.add(key)
            reason = self._unavailable(t)
            if reason:
                raise _Reject("ITEM_UNAVAILABLE", reason)
        # A proposer may ask for beans from their own hand too; checking their own hand
        # leaks nothing. Other players' hands are checked only when they accept.
        own = [t for t in transfers if t.from_ == proposer]
        reason = self._hand_bean_shortfall(proposer, own)
        if reason:
            raise _Reject("ITEM_UNAVAILABLE", reason)

    def _hand_bean_shortfall(self, seat: int, transfers: list[Transfer]) -> str | None:
        """Why `seat` can't cover these transfers' HandBean items, or None if it can."""
        hand = self.state.players[seat].hand
        reserved = {t.item.card_id for t in transfers if isinstance(t.item, HandCard)}
        free = [c for c in hand if c.id not in reserved]
        for bean in {t.item.bean for t in transfers if isinstance(t.item, HandBean)}:
            needed = sum(
                1 for t in transfers if isinstance(t.item, HandBean) and t.item.bean == bean
            )
            have = sum(1 for c in free if c.bean == bean)
            if have < needed:
                return f"Seat {seat} needs {needed} {bean.value} in hand but has {have}."
        return None

    def _accept_problem(
        self, player: int, offer: Offer, card_ids: list[int]
    ) -> tuple[str, str] | None:
        """Why `player` can't accept `offer` with these card choices, or None."""
        mine = [t for t in offer.transfers if t.from_ == player]
        beans = [t.item.bean for t in mine if isinstance(t.item, HandBean)]
        if card_ids:
            if not beans:
                return ("INVALID_CHOICE", "card_ids only apply to HandBean items you give.")
            if len(set(card_ids)) != len(card_ids):
                return ("INVALID_CHOICE", "card_ids contains the same card twice.")
            hand = {c.id: c for c in self.state.players[player].hand}
            for cid in card_ids:
                if cid not in hand:
                    return ("INVALID_CHOICE", f"Card {cid} is not in your hand.")
                if hand[cid].bean not in beans:
                    return (
                        "INVALID_CHOICE",
                        f"Card {cid} is {hand[cid].bean.value}; this offer asks you for "
                        + ", ".join(sorted({b.value for b in beans}))
                        + ".",
                    )
        for t in mine:
            reason = self._unavailable(t)
            if reason:
                return ("ITEM_UNAVAILABLE", reason)
        reason = self._hand_bean_shortfall(player, mine)
        if reason:
            return ("ITEM_UNAVAILABLE", reason)
        return None

    def _unavailable(self, t: Transfer) -> str | None:
        s = self.state
        match t.item:
            case HandCard(card_id=cid):
                if not any(c.id == cid for c in s.players[t.from_].hand):
                    return f"Card {cid} is not in seat {t.from_}'s hand."
            case FaceUpCard(slot=slot):
                if t.from_ != s.active_player:
                    return "Only the active player can give face-up cards."
                if not 0 <= slot < len(s.face_up) or s.face_up[slot] is None:
                    return f"There is no face-up card in slot {slot}."
            case HandBean():
                pass  # checked per player by _hand_bean_shortfall
        return None

    def _find_offer(self, offer_id: int) -> Offer:
        for offer in self.state.open_offers:
            if offer.id == offer_id:
                return offer
        raise _Reject("NO_SUCH_OFFER", f"There is no open offer {offer_id}.")

    # ------------------------------------------------------------ effects

    def _apply(self, player: int, action: Action) -> None:
        s = self.state
        match action:
            case Harvest(field=f):
                self._harvest(player, f, reason="action")
            case PlantFromHand(field=f):
                card = s.players[player].hand.pop(0)
                self._plant(player, f, card, source="hand")
                s.plants_this_turn += 1
                if s.plants_this_turn >= PLANT_PHASE_MAX or not s.players[player].hand:
                    self._start_flip_and_trade()
            case PlantCard(card_id=cid, field=f):
                me = s.players[player]
                card = next(c for c in me.received if c.id == cid)
                me.received.remove(card)
                self._plant(player, f, card, source="received")
                if self._next_receiver() is None:
                    self._finish_plant_received()
            case Pass(still_discussing=still_discussing):
                if s.phase is Phase.PLANT:
                    self._start_flip_and_trade()
                else:
                    # A "still discussing" pass uses up the slot but doesn't count toward
                    # everyone passing, so trading continues (up to max_ticks).
                    self._advance_trade_slot(passed_by=None if still_discussing else player)
            case ProposeOffer(transfers=transfers):
                self._propose(player, transfers)
                self._advance_trade_slot(passed_by=None)
            case AcceptOffer():
                self._accept(player, action)
                self._advance_trade_slot(passed_by=None)
            case RejectOffer(offer_id=oid):
                self._resolve_offer(self._find_offer(oid), "rejected", by=player)
                self._advance_trade_slot(passed_by=None)
            case WithdrawOffer(offer_id=oid):
                self._resolve_offer(self._find_offer(oid), "withdrawn", by=player)
                self._advance_trade_slot(passed_by=None)

    def _plant(self, player: int, field: int, card: Card, source: str) -> None:
        self.state.players[player].fields[field].cards.append(card)
        self._emit(
            EventType.CARD_PLANTED,
            player,
            {"player": player, "card": _card_json(card), "field": field, "source": source},
        )

    def _harvest(self, player: int, field: int, reason: str) -> None:
        s = self.state
        bean_field = s.players[player].fields[field]
        cards = bean_field.cards
        bean = cards[0].bean
        coins = coins_for(s.config.payouts.get(bean, {}), len(cards))
        s.players[player].coins.extend(cards[:coins])
        discarded = cards[coins:]
        s.discard.extend(discarded)
        s.players[player].fields[field] = BeanField()
        self._emit(
            EventType.FIELD_HARVESTED,
            player,
            {
                "player": player,
                "field": field,
                "bean": bean.value,
                "count": len(cards),
                "coins": coins,
                "discarded": [_card_json(c) for c in discarded],
                "reason": reason,
            },
        )

    def _propose(self, proposer: int, transfers: list[Transfer]) -> None:
        s = self.state
        offer = Offer(
            id=s.next_offer_id,
            proposer=proposer,
            transfers=list(transfers),
            accepted_by=[proposer],
        )
        s.next_offer_id += 1
        s.open_offers.append(offer)
        self._emit(
            EventType.OFFER_PROPOSED,
            proposer,
            {
                "offer_id": offer.id,
                "proposer": proposer,
                "participants": offer.participants,
                "transfers": [self._describe_proposed(t) for t in transfers],
            },
        )

    def _describe_proposed(self, t: Transfer) -> dict[str, Any]:
        """Public description of a proposed transfer. A HandBean names only the bean."""
        s = self.state
        base: dict[str, Any] = {"from": t.from_, "to": t.to}
        match t.item:
            case HandCard(card_id=cid):
                card = next(c for c in s.players[t.from_].hand if c.id == cid)
                return {**base, "source": "hand", "slot": None, "card": _card_json(card)}
            case FaceUpCard(slot=slot):
                face = s.face_up[slot]
                assert face is not None
                return {**base, "source": "face_up", "slot": slot, "card": _card_json(face)}
            case HandBean(bean=bean):
                return {
                    **base,
                    "source": "hand_bean",
                    "slot": None,
                    "bean": bean.value,
                    "card": None,
                }
        raise AssertionError("unreachable")

    def _accept(self, player: int, action: AcceptOffer) -> None:
        offer = self._find_offer(action.offer_id)
        offer.accepted_by.append(player)
        if action.card_ids:
            offer.chosen_cards[player] = list(action.card_ids)
        if set(offer.accepted_by) != set(offer.participants):
            return
        resolved = self._resolve_cards(offer)
        if isinstance(resolved, str):
            self._resolve_offer(offer, "cancelled", by=player, detail=resolved)
            return
        moved = []
        for t, card in zip(offer.transfers, resolved, strict=True):
            source = "face_up" if isinstance(t.item, FaceUpCard) else "hand"
            slot = t.item.slot if isinstance(t.item, FaceUpCard) else None
            moved.append(
                {
                    "from": t.from_,
                    "to": t.to,
                    "source": source,
                    "slot": slot,
                    "card": _card_json(card),
                }
            )
        self._execute(offer, resolved)
        self._emit(EventType.TRADE_EXECUTED, player, {"offer_id": offer.id, "transfers": moved})
        self._resolve_offer(offer, "accepted", by=player)

    def _resolve_cards(self, offer: Offer) -> list[Card] | str:
        """Pick the concrete card for every transfer, or say why the trade can't go through."""
        s = self.state
        cards: list[Card | None] = [None] * len(offer.transfers)
        taken: set[int] = set()
        for i, t in enumerate(offer.transfers):
            reason = self._unavailable(t)
            if reason:
                return reason
            match t.item:
                case HandCard(card_id=cid):
                    cards[i] = next(c for c in s.players[t.from_].hand if c.id == cid)
                    taken.add(cid)
                case FaceUpCard(slot=slot):
                    cards[i] = s.face_up[slot]
                case HandBean():
                    pass
        for i, t in enumerate(offer.transfers):
            if not isinstance(t.item, HandBean):
                continue
            bean = t.item.bean
            candidates = [
                c for c in s.players[t.from_].hand if c.bean == bean and c.id not in taken
            ]
            if not candidates:
                return f"Seat {t.from_} has no {bean.value} left to give."
            named = offer.chosen_cards.get(t.from_, [])
            preferred = [c for cid in named for c in candidates if c.id == cid]
            pick = preferred[0] if preferred else candidates[0]
            cards[i] = pick
            taken.add(pick.id)
        assert all(c is not None for c in cards)
        return [c for c in cards if c is not None]

    def _execute(self, offer: Offer, cards: list[Card]) -> None:
        s = self.state
        for t, card in zip(offer.transfers, cards, strict=True):
            if isinstance(t.item, FaceUpCard):
                s.face_up[t.item.slot] = None
            else:
                s.players[t.from_].hand.remove(card)
            s.players[t.to].received.append(card)

    def _resolve_offer(
        self, offer: Offer, outcome: str, by: int | None, detail: str | None = None
    ) -> None:
        self.state.open_offers.remove(offer)
        payload: dict[str, Any] = {"offer_id": offer.id, "outcome": outcome, "by": by}
        if detail:
            payload["detail"] = detail
        self._emit(EventType.OFFER_RESOLVED, by, payload)

    # ------------------------------------------------------- phase flow

    def _start_phase(self, phase: Phase, **extra: Any) -> None:
        s = self.state
        s.phase = phase
        self._emit(
            EventType.PHASE_STARTED,
            None,
            {"phase": phase.value, "active_player": s.active_player, "turn": s.turn, **extra},
        )

    def _start_plant_phase(self) -> None:
        self.state.plants_this_turn = 0
        self._start_phase(Phase.PLANT)
        if not self.state.players[self.state.active_player].hand:
            self._start_flip_and_trade()

    def _start_flip_and_trade(self) -> None:
        s = self.state
        self._start_phase(Phase.FLIP_AND_TRADE)
        flipped: list[Card | None] = [None] * FLIP_COUNT
        for slot in range(FLIP_COUNT):
            if s.game_ending:
                break
            card = self._draw_one()
            if card is None:
                break
            flipped[slot] = card
        s.face_up = flipped
        self._emit(
            EventType.CARDS_FLIPPED,
            s.active_player,
            {
                "cards": [_card_json(c) if c else None for c in flipped],
                "deck_size": len(s.deck),
            },
        )
        s.negotiation_tick = 0
        s.tick_slot = 0
        s.passes_this_tick = []

    def _trade_slot_player(self) -> int:
        s = self.state
        return (s.active_player + s.tick_slot) % self.num_players

    def _advance_trade_slot(self, passed_by: int | None) -> None:
        s = self.state
        if passed_by is not None:
            s.passes_this_tick.append(passed_by)
        s.tick_slot += 1
        if s.tick_slot < self.num_players:
            return
        everyone_passed = len(s.passes_this_tick) == self.num_players
        if everyone_passed or s.negotiation_tick + 1 >= s.config.max_ticks:
            self._end_trading()
            return
        s.negotiation_tick += 1
        s.tick_slot = 0
        s.passes_this_tick = []

    def _end_trading(self) -> None:
        s = self.state
        for offer in list(s.open_offers):
            self._resolve_offer(offer, "expired", by=None)
        kept = [c for c in s.face_up if c is not None]
        s.players[s.active_player].received.extend(kept)
        s.face_up = [None] * FLIP_COUNT
        self._start_phase(Phase.PLANT_RECEIVED, kept_face_up=[_card_json(c) for c in kept])
        if self._next_receiver() is None:
            self._finish_plant_received()

    def _next_receiver(self) -> int | None:
        s = self.state
        for offset in range(self.num_players):
            seat = (s.active_player + offset) % self.num_players
            if s.players[seat].received:
                return seat
        return None

    def _finish_plant_received(self) -> None:
        if self.state.game_ending:
            self._end_game()
        else:
            self._draw_phase()

    def _draw_phase(self) -> None:
        s = self.state
        self._start_phase(Phase.DRAW)
        drawn = self._draw_cards(DRAW_COUNT)
        s.players[s.active_player].hand.extend(drawn)
        self._emit_draw(s.active_player, drawn, reason="draw")
        if s.game_ending:
            self._end_game()
            return
        s.active_player = (s.active_player + 1) % self.num_players
        s.turn += 1
        self._start_plant_phase()

    # ------------------------------------------------------------- deck

    def _draw_cards(self, count: int) -> list[Card]:
        drawn: list[Card] = []
        for _ in range(count):
            if self.state.game_ending:
                break
            card = self._draw_one()
            if card is None:
                break
            drawn.append(card)
        return drawn

    def _draw_one(self) -> Card | None:
        """Take the top card. When the deck runs out, count an exhaustion and reshuffle."""
        s = self.state
        if not s.deck and not s.game_ending:
            # Only reachable when a reshuffle found an empty discard pile.
            self._exhaust()
        if not s.deck:
            return None
        card = s.deck.pop(0)
        if not s.deck:
            self._exhaust()
        return card

    def _exhaust(self) -> None:
        s = self.state
        s.deck_exhaustions += 1
        s.game_ending = s.deck_exhaustions >= s.config.max_exhaustions
        self._emit(
            EventType.DECK_EXHAUSTED,
            None,
            {"exhaustions": s.deck_exhaustions, "game_ending": s.game_ending},
        )
        if s.game_ending:
            return
        s.deck = s.discard
        s.discard = []
        _rng(s.seed, f"reshuffle:{s.deck_exhaustions}").shuffle(s.deck)
        self._emit(
            EventType.DECK_RESHUFFLED,
            None,
            {"exhaustions": s.deck_exhaustions, "deck_size": len(s.deck)},
        )

    def _emit_draw(self, player: int, cards: list[Card], reason: str) -> None:
        deck_size = len(self.state.deck)
        others = [p for p in range(self.num_players) if p != player]
        self._emit(
            EventType.CARDS_DRAWN,
            player,
            {
                "player": player,
                "cards": [_card_json(c) for c in cards],
                "count": len(cards),
                "deck_size": deck_size,
                "reason": reason,
            },
            [player],
        )
        self._emit(
            EventType.CARDS_DRAWN,
            player,
            {"player": player, "count": len(cards), "deck_size": deck_size, "reason": reason},
            others,
        )

    # --------------------------------------------------------- game end

    def _end_game(self) -> None:
        s = self.state
        s.phase = Phase.GAME_OVER
        for seat, p in enumerate(s.players):
            for f, bean_field in enumerate(p.fields):
                if bean_field.cards:
                    self._harvest(seat, f, reason="game_end")
        n = self.num_players
        coins = [len(p.coins) for p in s.players]
        hand_sizes = [len(p.hand) for p in s.players]
        ranking = sorted(
            range(n),
            key=lambda seat: (-coins[seat], -hand_sizes[seat], (seat - s.first_player) % n),
        )
        s.result = GameResult(
            coins=coins, hand_sizes=hand_sizes, ranking=ranking, winner=ranking[0]
        )
        self._emit(EventType.GAME_ENDED, None, s.result.model_dump(mode="json"))

    # ------------------------------------------------------------ log

    def _emit(
        self,
        type_: EventType,
        actor: int | None,
        payload: dict[str, Any],
        visibility: Visibility = PUBLIC,
    ) -> Event:
        event = Event(
            seq=self.state.event_seq,
            type=type_,
            actor=actor,
            payload=payload,
            visibility=visibility,
        )
        self.state.event_seq += 1
        self.events.append(event)
        return event

    def _reject(self, player: int, raw_json: Any, code: str, message: str) -> Rejection:
        visibility: Visibility = [player] if 0 <= player < self.num_players else []
        self._emit(
            EventType.ACTION_REJECTED,
            player,
            {"action": raw_json, "code": code, "message": message},
            visibility,
        )
        return Rejection(code=code, message=message, legal_actions=self.legal_actions(player))


# ----------------------------------------------------------------- helpers


def _rng(seed: int, purpose: str) -> random.Random:
    """A fresh RNG for one purpose. String seeds hash deterministically across runs."""
    return random.Random(f"{seed}:{purpose}")


def _fits(player: PlayerState, field: int, card: Card) -> bool:
    bean = player.fields[field].bean
    return bean is None or bean == card.bean


def _connected(participants: list[int], transfers: list[Transfer]) -> bool:
    if not participants:
        return False
    adjacency: dict[int, set[int]] = {p: set() for p in participants}
    for t in transfers:
        adjacency[t.from_].add(t.to)
        adjacency[t.to].add(t.from_)
    seen = {participants[0]}
    stack = [participants[0]]
    while stack:
        for nxt in adjacency[stack.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen) == len(participants)


def _summarize(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(x) for x in err["loc"])
        parts.append(f"{loc}: {err['msg']}" if loc else err["msg"])
    return "Malformed action. " + "; ".join(parts)
