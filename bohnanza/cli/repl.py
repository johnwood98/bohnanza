"""Text REPL for human players. Clunky on purpose (spec: Front ends).

uv run bohnanza --seed 7            # you are seat 0, random agents fill the rest
uv run bohnanza --seed 7 --opponents heuristic   # play against the greedy heuristic
uv run bohnanza --seed 7 --watch    # four random agents, printed as they play
uv run bohnanza --seed 7 --log logs/mygame.jsonl   # save the game, chat included
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from bohnanza.agents.base import Agent, OutgoingMessage
from bohnanza.agents.heuristic import HeuristicAgent
from bohnanza.agents.random import RandomAgent
from bohnanza.api.session import ChatMessageView, Observation, Table
from bohnanza.api.views import PlayerView
from bohnanza.engine.actions import (
    Accepted,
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
    Rejection,
    RejectOffer,
    Transfer,
    WithdrawOffer,
)
from bohnanza.engine.cards import BeanType
from bohnanza.engine.config import GameConfig
from bohnanza.engine.state import Phase
from bohnanza.runner.game_runner import GameRunner
from bohnanza.runner.logs import write_game_log

HELP = """\
Commands
  plant <field>                  Plant phase: plant the front card of your hand
  plant <card_id> <field>        Plant received cards: plant one of your received cards
  harvest <field>                harvest a field (any time it's your decision)
  offer p<N> give <items> [receive <items>]
                                 give: a bean name from your hand (red), a card id (#12),
                                 or a face-up slot (face0, face1) if you're active.
                                 receive: a bean name (one of that bean from their hand)
                                 or a face-up slot. Comma-separate several items.
  accept <offer_id> [#id ...]    optionally name which of your cards to give for beans
  reject <offer_id> | withdraw <offer_id>
  pass                           end your planting, or pass this trading slot
  say all <text> | say p<N> <text>
  show | legal | help | quit
"""


class QuitGame(Exception):
    pass


class CommandError(ValueError):
    pass


def parse_command(line: str, view: PlayerView) -> Action | OutgoingMessage | str:
    """Turn one REPL line into an action, a chat message, or a meta command name."""
    words = line.split()
    if not words:
        raise CommandError("Type a command, or 'help'.")
    cmd, args = words[0].lower(), words[1:]
    if cmd in ("help", "show", "legal", "quit"):
        return cmd
    if cmd == "pass":
        return Pass()
    if cmd == "plant":
        nums = _ints(args, 1, 2)
        if len(nums) == 1:
            return PlantFromHand(field=nums[0])
        return PlantCard(card_id=nums[0], field=nums[1])
    if cmd == "harvest":
        return Harvest(field=_ints(args, 1, 1)[0])
    if cmd == "accept":
        nums = _ints(args, 1, 1 + 10)
        return AcceptOffer(offer_id=nums[0], card_ids=nums[1:])
    if cmd in ("reject", "withdraw"):
        oid = _ints(args, 1, 1)[0]
        if cmd == "reject":
            return RejectOffer(offer_id=oid)
        return WithdrawOffer(offer_id=oid)
    if cmd == "say":
        if len(args) < 2:
            raise CommandError("Usage: say all <text>  or  say p2 <text>")
        to: int | Literal["all"] = "all" if args[0].lower() == "all" else _seat(args[0])
        return OutgoingMessage(to=to, text=" ".join(args[1:]).strip('"'))
    if cmd == "offer":
        return _parse_offer(args, view)
    raise CommandError(f"Unknown command '{cmd}'. Type 'help'.")


def _ints(args: list[str], lo: int, hi: int) -> list[int]:
    if not lo <= len(args) <= hi:
        raise CommandError("Wrong number of arguments. Type 'help'.")
    try:
        return [int(a.lstrip("#")) for a in args]
    except ValueError as exc:
        raise CommandError("Expected numbers. Type 'help'.") from exc


def _seat(word: str) -> int:
    if not word.lower().startswith("p") or not word[1:].isdigit():
        raise CommandError(f"'{word}' is not a seat; use p0, p1, ...")
    return int(word[1:])


def _parse_offer(args: list[str], view: PlayerView) -> ProposeOffer:
    if not args:
        raise CommandError("Usage: offer p<N> give <items> [receive <items>]")
    partner = _seat(args[0])
    give: list[str] = []
    receive: list[str] = []
    bucket: list[str] | None = None
    for word in args[1:]:
        low = word.lower()
        if low == "give":
            bucket = give
        elif low == "receive":
            bucket = receive
        elif bucket is None:
            raise CommandError("Say 'give' or 'receive' before the items.")
        else:
            bucket += [w for w in low.split(",") if w]
    if not give and not receive:
        raise CommandError("An offer needs at least one item.")
    used: set[int] = set()
    me = view.me
    transfers = [Transfer(from_=me, to=partner, item=_my_item(w, view, used)) for w in give]
    for word in receive:
        item: Item = _face_up(word) if word.startswith("face") else HandBean(bean=_bean(word))
        transfers.append(Transfer(from_=partner, to=me, item=item))
    return ProposeOffer(transfers=transfers)


def _face_up(word: str) -> FaceUpCard:
    try:
        return FaceUpCard(slot=int(word.removeprefix("face")))
    except ValueError as exc:
        raise CommandError(f"'{word}' is not a face-up slot; use face0 or face1.") from exc


def _bean(word: str) -> BeanType:
    try:
        return BeanType(word)
    except ValueError as exc:
        names = ", ".join(b.value for b in BeanType)
        raise CommandError(f"'{word}' is not a bean. Beans: {names}") from exc


def _my_item(word: str, view: PlayerView, used: set[int]) -> Item:
    if word.startswith("face"):
        return _face_up(word)
    if word.lstrip("#").isdigit():
        cid = int(word.lstrip("#"))
        used.add(cid)
        return HandCard(card_id=cid)
    bean = _bean(word)
    for card in view.my_hand:
        if card.bean == bean and card.id not in used:
            used.add(card.id)
            return HandCard(card_id=card.id)
    raise CommandError(f"You have no {bean.value} left in your hand to give.")


# ---------------------------------------------------------------- rendering


def render(obs: Observation) -> str:
    v, aw = obs.view, obs.awaiting
    lines = [
        f"--- Turn {v.turn} | active p{v.active_player} | {v.phase.value} | "
        f"tick {aw.negotiation_tick} | deck {v.deck_size} | exhaustions {v.deck_exhaustions}",
    ]
    face = [f"face{i}={c.bean.value}" if c else f"face{i}=-" for i, c in enumerate(v.face_up)]
    lines.append("Face up: " + " ".join(face))
    for seat in v.seats:
        fields = " | ".join(
            f"{f.bean.value} x{f.count}" if f.bean else "empty" for f in seat.fields
        )
        tag = " (you)" if seat.seat == v.me else ""
        extra = (
            "  to plant: " + ", ".join(f"#{c.id} {c.bean.value}" for c in seat.received)
            if seat.received
            else ""
        )
        lines.append(
            f"  p{seat.seat}{tag}: coins {seat.coins}, hand {seat.hand_size}, "
            f"fields [{fields}]{extra}"
        )
    hand = ", ".join(f"#{c.id} {c.bean.value}" for c in v.my_hand) or "(empty)"
    lines.append(f"Your hand (front first): {hand}")
    for offer in v.open_offers:
        parts = [_describe(t) for t in offer.transfers]
        lines.append(f"  offer {offer.offer_id} by p{offer.proposer}: " + "; ".join(parts))
    if v.result:
        lines.append(f"Game over. Coins {v.result['coins']}, winner p{v.result['winner']}")
    return "\n".join(lines)


def _describe(t: dict[str, Any]) -> str:
    arrow = f"p{t['from']}->p{t['to']}"
    if t["source"] == "hand_bean":
        return f"{arrow} one {t['bean']} from hand"
    where = f" (face{t['slot']})" if t["source"] == "face_up" else f" #{t['card']['id']}"
    return f"{arrow} {t['card']['bean']}{where}"


def render_legal(legal: LegalActions) -> str:
    parts = [a.model_dump_json(exclude_defaults=False) for a in legal.actions]
    if legal.can_propose_offer:
        parts.append("offer ... (ProposeOffer)")
    return "Legal: " + ("; ".join(parts) if parts else "nothing right now")


# ---------------------------------------------------------------- human seat


class HumanAgent:
    """Implements the Agent interface by reading commands from a prompt."""

    def __init__(
        self,
        input_fn: Callable[[str], str] | None = None,
        print_fn: Callable[[str], None] = print,
    ) -> None:
        # Look up input() at call time, so tests and wrappers can replace it.
        self.input: Callable[[str], str] = input_fn or (lambda prompt: input(prompt))
        self.print = print_fn

    def act(
        self,
        observation: Observation,
        legal_actions: LegalActions,
        new_messages: list[ChatMessageView],
    ) -> tuple[Action, list[OutgoingMessage]]:
        for m in new_messages:
            self.print(f'[chat] p{m.sender} -> {m.to}: "{m.text}"')
        self.print(render(observation))
        outgoing: list[OutgoingMessage] = []
        while True:
            try:
                line = self.input(f"p{observation.view.me}> ")
            except EOFError as exc:
                raise QuitGame from exc
            try:
                parsed = parse_command(line, observation.view)
            except CommandError as err:
                self.print(str(err))
                continue
            if isinstance(parsed, OutgoingMessage):
                outgoing.append(parsed)
                self.print(f"(message to {parsed.to} will be sent with your action)")
            elif parsed == "quit":
                raise QuitGame
            elif parsed == "help":
                self.print(HELP)
            elif parsed == "show":
                self.print(render(observation))
            elif parsed == "legal":
                self.print(render_legal(legal_actions))
            elif not isinstance(parsed, str):
                return parsed, outgoing

    def on_result(self, result: Accepted | Rejection) -> None:
        if isinstance(result, Rejection):
            self.print(f"Rejected ({result.code}): {result.message}")


class WatchingAgent(RandomAgent):
    """A random agent that prints each decision, for --watch."""

    def __init__(self, seed: str, print_fn: Callable[[str], None] = print) -> None:
        super().__init__(seed)
        self.print = print_fn

    def act(
        self,
        observation: Observation,
        legal_actions: LegalActions,
        new_messages: list[ChatMessageView],
    ) -> tuple[Action, list[OutgoingMessage]]:
        action, msgs = super().act(observation, legal_actions, new_messages)
        if observation.view.phase is not Phase.FLIP_AND_TRADE or action.type != "Pass":
            self.print(f"p{observation.view.me}: {action.model_dump_json()}")
        return action, msgs


def _save_log(
    path: Path | None, seed: int, config: GameConfig, seats: list[str], table: Table | None
) -> None:
    if path is None or table is None:
        return
    write_game_log(path, game_id=path.stem, seed=seed, config=config, seats=seats, events=table.log)
    print(f"Game log saved to {path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bohnanza", description="Play Bohnanza in a terminal.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--players", type=int, default=4, choices=(4, 5))
    parser.add_argument("--seat", type=int, default=0, help="your seat (default 0)")
    parser.add_argument("--max-ticks", type=int, default=8)
    parser.add_argument("--watch", action="store_true", help="agents only, printed as they play")
    parser.add_argument(
        "--opponents",
        choices=("random", "heuristic"),
        default="random",
        help="agent type for the other seats (default random)",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="save the game (including chat) as a JSONL log, even if you quit early",
    )
    args = parser.parse_args(argv)

    config = GameConfig(num_players=args.players, max_ticks=args.max_ticks)
    agents: list[Agent] = []
    for seat in range(args.players):
        if not args.watch and seat == args.seat:
            agents.append(HumanAgent())
        elif args.watch and args.opponents == "random":
            agents.append(WatchingAgent(f"{args.seed}:agent:{seat}"))
        elif args.opponents == "heuristic":
            agents.append(HeuristicAgent(f"{args.seed}:agent:{seat}"))
        else:
            agents.append(RandomAgent(f"{args.seed}:agent:{seat}"))
    if not args.watch:
        print(HELP)
    names = [
        "human" if not args.watch and seat == args.seat else args.opponents
        for seat in range(args.players)
    ]
    runner = GameRunner(agents, config)
    try:
        table = runner.run(args.seed)
    except (QuitGame, KeyboardInterrupt):
        print("\nBye.")
        _save_log(args.log, args.seed, config, names, runner.table)
        return 0
    _save_log(args.log, args.seed, config, names, table)
    result = table.game.state.result
    assert result is not None
    print(
        f"Game over after {table.game.state.turn} turns. Coins: {result.coins}. "
        f"Winner: p{result.winner}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
