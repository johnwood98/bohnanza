"""CLI command parsing and a scripted human seat."""

from pathlib import Path

import pytest

from bohnanza.agents.base import OutgoingMessage
from bohnanza.api.views import PlayerView
from bohnanza.cli.repl import CommandError, HumanAgent, main, parse_command
from bohnanza.engine.actions import (
    AcceptOffer,
    FaceUpCard,
    HandBean,
    HandCard,
    Harvest,
    Pass,
    PlantCard,
    PlantFromHand,
    ProposeOffer,
    Transfer,
)
from bohnanza.engine.cards import BeanType, Card


def _view() -> PlayerView:
    return PlayerView(
        me=0,
        num_players=4,
        my_hand=[Card(id=3, bean=BeanType.RED), Card(id=8, bean=BeanType.RED)],
    )


def test_simple_commands() -> None:
    v = _view()
    assert parse_command("plant 1", v) == PlantFromHand(field=1)
    assert parse_command("plant 12 0", v) == PlantCard(card_id=12, field=0)
    assert parse_command("harvest 0", v) == Harvest(field=0)
    assert parse_command("pass", v) == Pass()
    assert parse_command('say all "anyone need blue?"', v) == OutgoingMessage(
        to="all", text="anyone need blue?"
    )


def test_offer_command_resolves_beans_from_own_hand() -> None:
    offer = parse_command("offer p2 give red,red receive face1,soy", _view())
    assert offer == ProposeOffer(
        transfers=[
            Transfer(from_=0, to=2, item=HandCard(card_id=3)),
            Transfer(from_=0, to=2, item=HandCard(card_id=8)),
            Transfer(from_=2, to=0, item=FaceUpCard(slot=1)),
            Transfer(from_=2, to=0, item=HandBean(bean=BeanType.SOY)),
        ]
    )


def test_accept_can_name_cards() -> None:
    assert parse_command("accept 4 #12 15", _view()) == AcceptOffer(offer_id=4, card_ids=[12, 15])


@pytest.mark.parametrize(
    "line",
    ["offer p2 give blue", "offer p2 receive purple", "offer x give red", "plant", "dance"],
)
def test_bad_commands_raise_command_error(line: str) -> None:
    with pytest.raises(CommandError):
        parse_command(line, _view())


def test_human_agent_turns_typed_lines_into_actions() -> None:
    lines = iter(["dance", "legal", "say p1 hi", "pass"])
    printed: list[str] = []
    agent = HumanAgent(input_fn=lambda _: next(lines), print_fn=printed.append)
    from bohnanza.api.session import Table
    from bohnanza.engine.rules import Game

    table = Table(Game.new(seed=2))
    active = table.game.state.active_player
    session = table.session(active)
    action, msgs = agent.act(session.get_observation(), session.list_legal_actions(), [])
    assert action == Pass()
    assert msgs == [OutgoingMessage(to=1, text="hi")]
    assert any("Your hand" in line for line in printed)
    assert any("Unknown command" in line for line in printed)
    assert any(line.startswith("Legal:") for line in printed)


def test_watch_mode_plays_a_full_game(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--seed", "3", "--watch"]) == 0
    out = capsys.readouterr().out
    assert "Game over after" in out


def test_watch_heuristics(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--seed", "1", "--watch", "--opponents", "heuristic"]) == 0
    assert "Game over after" in capsys.readouterr().out


def test_log_option_saves_a_replayable_game(tmp_path: Path) -> None:
    from bohnanza.engine.replay import replay_matches
    from bohnanza.runner.logs import read_game_log

    path = tmp_path / "g.jsonl"
    assert main(["--seed", "2", "--watch", "--log", str(path)]) == 0
    header, rec = read_game_log(path)
    assert header["seats"] == ["random"] * 4
    assert replay_matches(rec)


def test_quitting_still_saves_the_log_with_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bohnanza.engine.replay import replay_matches
    from bohnanza.runner.logs import read_game_log

    lines = iter(["say all anyone need blue?", "harvest 0", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    path = tmp_path / "q.jsonl"
    assert main(["--seed", "2", "--seat", "0", "--log", str(path)]) == 0
    header, rec = read_game_log(path)
    assert header["seats"][0] == "human"
    chat = [e for e in rec.events if e.type == "ChatMessage"]
    assert replay_matches(rec)
    # The message goes out together with the next action, accepted or not.
    assert [e.payload["text"] for e in chat] == ["anyone need blue?"]
