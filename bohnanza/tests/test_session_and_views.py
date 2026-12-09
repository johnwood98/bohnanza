"""The five player calls, chat, timestamps and rejection shape."""

from itertools import count

from bohnanza.api.session import Table
from bohnanza.engine.actions import Accepted, Pass, Rejection
from bohnanza.engine.events import EventType
from bohnanza.engine.rules import Game


def _table() -> Table:
    ticks = count(1000)
    return Table(Game.new(seed=5), clock=lambda: float(next(ticks)))


def test_observation_shows_own_hand_only() -> None:
    table = _table()
    s0, s1 = table.session(0), table.session(1)
    v0 = s0.get_observation().view
    assert v0.my_hand == table.game.state.players[0].hand
    assert all(seat.hand_size == 5 for seat in v0.seats)
    assert s1.get_observation().view.my_hand == table.game.state.players[1].hand


def test_awaiting_and_legal_actions() -> None:
    table = _table()
    active = table.game.state.active_player
    obs = table.session(active).get_observation()
    assert obs.awaiting.player == active
    assert obs.awaiting.kind == "plant"
    assert table.session(active).list_legal_actions().actions
    other = (active + 1) % 4
    assert table.session(other).list_legal_actions().actions == []


def test_rejection_is_structured_and_logged() -> None:
    table = _table()
    other = (table.game.state.active_player + 1) % 4
    result = table.session(other).submit_action({"type": "Pass"})
    assert isinstance(result, Rejection)
    assert result.ok is False
    assert result.code == "NOT_YOUR_TURN"
    assert result.message
    assert table.log[-1].type is EventType.ACTION_REJECTED
    assert table.log[-1].visibility == [other]


def test_malformed_action_is_rejected_not_raised() -> None:
    table = _table()
    active = table.game.state.active_player
    result = table.session(active).submit_action({"type": "PlantFromHand"})  # no field
    assert isinstance(result, Rejection)
    assert result.code == "INVALID_ACTION"
    assert "field" in result.message


def test_submit_returns_only_events_visible_to_player() -> None:
    table = _table()
    active = table.game.state.active_player
    session = table.session(active)
    legal = session.list_legal_actions().actions
    result = session.submit_action(legal[-1])
    assert isinstance(result, Accepted)
    assert all(e.visible_to(active) for e in result.events)


def test_private_chat_is_seen_by_sender_and_recipient_only() -> None:
    table = _table()
    table.session(0).send_message(2, "want my red?")
    table.session(1).send_message("all", "anyone need blue?")
    assert [m.text for m in table.session(2).read_messages()] == [
        "want my red?",
        "anyone need blue?",
    ]
    assert [m.text for m in table.session(3).read_messages()] == ["anyone need blue?"]
    since = table.session(2).read_messages()[0].seq
    assert [m.text for m in table.session(2).read_messages(since)] == ["anyone need blue?"]


def test_chat_never_changes_game_state() -> None:
    table = _table()
    before = table.game.state.model_copy(deep=True)
    table.session(0).send_message("all", "hello")
    after = table.game.state
    assert after.model_copy(update={"event_seq": before.event_seq}) == before


def test_bad_chat_recipient_is_rejected() -> None:
    table = _table()
    result = table.session(0).send_message(9, "hi")
    assert isinstance(result, Rejection)
    assert result.code == "INVALID_RECIPIENT"


def test_session_stamps_time_engine_does_not() -> None:
    table = _table()
    table.session(table.game.state.active_player).submit_action(Pass())
    assert all(e.timestamp is None for e in table.game.events)
    assert all(e.timestamp is not None for e in table.log)
