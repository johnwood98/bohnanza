"""The Claude agent's decision loop, driven by fake clients (never the real API)."""

from __future__ import annotations

import anthropic
import httpx2

from bohnanza.agents.claude_agent import ClaudeAgent, action_schema, cost_usd
from bohnanza.agents.claude_prompts import NOTES_LIMIT
from bohnanza.agents.fake_claude import (
    RuleFollowingClient,
    ScriptedClient,
    submit,
    thinking,
    tool,
)
from bohnanza.agents.heuristic import HeuristicAgent
from bohnanza.api.session import PlayerSession, Table
from bohnanza.engine.actions import Accepted, PlantFromHand, Rejection
from bohnanza.engine.config import GameConfig
from bohnanza.engine.rules import Game
from bohnanza.runner.game_runner import GameRunner


def _seat_to_move(seed: int = 1) -> PlayerSession:
    game = Game.new(seed, GameConfig())
    player = game.awaiting().player
    assert player is not None
    return Table(game).session(player)


def _step(agent: ClaudeAgent, session: PlayerSession) -> Accepted | Rejection:
    action, outgoing = agent.act(session.get_observation(), session.list_legal_actions(), [])
    for msg in outgoing:
        session.send_message(msg.to, msg.text)
    result = session.submit_action(action)
    agent.on_result(result)
    return result


def test_chat_notes_and_action_in_one_reply_is_one_call() -> None:
    session = _seat_to_move()
    client = ScriptedClient(
        [
            [
                thinking("Plant, then say hello."),
                tool("send_message", to="all", text="hello table"),
                tool("update_notes", notes="Nobody has traded yet."),
                submit(type="PlantFromHand", field=0),
            ]
        ]
    )
    agent = ClaudeAgent(client)
    action, outgoing = agent.act(session.get_observation(), session.list_legal_actions(), [])

    assert action == PlantFromHand(field=0)
    assert [m.text for m in outgoing] == ["hello table"]
    assert agent.notes == "Nobody has traded yet."
    assert len(client.requests) == 1
    rec = agent.records[0]
    assert rec.outcome == "action" and rec.thinking == ["Plant, then say hello."]
    assert rec.cost_usd is not None and rec.cost_usd > 0
    request = client.requests[0]
    assert request["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(t["strict"] for t in request["tools"])
    assert "<legal_actions>" in request["messages"][0]["content"]


def test_rejection_is_retried_in_the_same_conversation() -> None:
    session = _seat_to_move()
    client = ScriptedClient(
        [
            [submit(type="Harvest", field=0), submit(type="PlantFromHand", field=1)],
            [submit(type="PlantFromHand", field=0)],
        ]
    )
    agent = ClaudeAgent(client)
    first = _step(agent, session)
    assert isinstance(first, Rejection)  # can't harvest an empty field
    second = _step(agent, session)
    assert isinstance(second, Accepted)

    retry = client.requests[1]["messages"]
    assert len(retry) == 3  # decision message, Claude's reply, our tool results
    results = retry[2]["content"]
    assert any(r["is_error"] and "Ignored" in r["content"] for r in results)  # 2nd submit
    assert any(r["is_error"] and r["content"].startswith("REJECTED") for r in results)
    assert [r.decision for r in agent.records] == [1, 1]
    assert [r.call for r in agent.records] == [1, 2]


def test_reply_without_action_gets_a_reminder() -> None:
    session = _seat_to_move()
    client = ScriptedClient(
        [[tool("think", thought="hmm")], [submit(type="PlantFromHand", field=0)]]
    )
    agent = ClaudeAgent(client)
    action, _ = agent.act(session.get_observation(), session.list_legal_actions(), [])
    assert action == PlantFromHand(field=0)
    last = client.requests[1]["messages"][-1]["content"]
    assert last[0]["type"] == "tool_result" and last[0]["content"] == "Noted."
    assert "submit_action" in last[-1]["text"]
    assert [r.outcome for r in agent.records] == ["no_action", "action"]


def test_malformed_action_is_corrected_within_the_decision() -> None:
    session = _seat_to_move()
    client = ScriptedClient([[submit(type="Fly")], [submit(type="PlantFromHand", field=0)]])
    agent = ClaudeAgent(client)
    action, _ = agent.act(session.get_observation(), session.list_legal_actions(), [])
    assert action == PlantFromHand(field=0)
    assert client.requests[1]["messages"][-1]["content"][0]["content"].startswith("INVALID_ACTION")


def test_call_cap_plays_the_fallback() -> None:
    session = _seat_to_move()
    client = ScriptedClient([[tool("think", thought="a")], [tool("think", thought="b")]])
    agent = ClaudeAgent(client, max_calls=2)
    legal = session.list_legal_actions()
    action, _ = agent.act(session.get_observation(), legal, [])
    assert action == legal.actions[0]  # Pass isn't legal before the first plant
    assert [f.reason for f in agent.fallbacks] == ["call_cap"]


def test_api_error_plays_the_fallback_and_is_counted() -> None:
    session = _seat_to_move()
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://example"))
    agent = ClaudeAgent(ScriptedClient([error]))
    action, _ = agent.act(session.get_observation(), session.list_legal_actions(), [])
    assert action in session.list_legal_actions().actions
    assert agent.api_error_fallbacks == 1
    assert agent.records[0].outcome == "api_error"


def test_notes_are_capped() -> None:
    session = _seat_to_move()
    long = "x" * (NOTES_LIMIT + 50)
    client = ScriptedClient(
        [[tool("update_notes", notes=long), submit(type="PlantFromHand", field=0)]]
    )
    agent = ClaudeAgent(client)
    agent.act(session.get_observation(), session.list_legal_actions(), [])
    assert len(agent.notes) == NOTES_LIMIT


def test_schema_and_prices() -> None:
    schema = action_schema()
    assert schema["additionalProperties"] is False
    assert "type" in schema["$defs"]["Pass"]["required"]
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert cost_usd("claude-haiku-5-5", usage) == 0.60
    assert cost_usd("unknown-model", usage) is None


def test_whole_game_through_the_fake_model() -> None:
    agents = [ClaudeAgent(RuleFollowingClient(seat)) for seat in range(2)]
    runner = GameRunner([*agents, HeuristicAgent(2), HeuristicAgent(3)])
    table = runner.run(3)
    assert table.game.state.result is not None
    assert all(a.records and not a.fallbacks for a in agents)
    # Seat-independent system prompt, so every seat can share one cached prefix.
    assert agents[0].system_prompt == agents[1].system_prompt
    assert sum(a.notes_updates for a in agents) > 0


def test_recipients_are_read_leniently_and_failures_are_reported() -> None:
    from bohnanza.agents.claude_agent import parse_recipient

    assert [parse_recipient(r) for r in ('"all"', " ALL ", "2", "p2", 3, "bob", -1)] == [
        "all",
        "all",
        2,
        2,
        3,
        None,
        None,
    ]
    session = _seat_to_move()
    me = session.player
    client = ScriptedClient(
        [
            [
                tool("send_message", to='"all"', text="hi all"),
                tool("send_message", to="bob", text="hi bob"),
                tool("send_message", to=str(me), text="hi me"),
                submit(type="PlantFromHand", field=0),
            ],
            [submit(type="Pass")],
        ]
    )
    agent = ClaudeAgent(client)
    action, outgoing = agent.act(session.get_observation(), session.list_legal_actions(), [])
    assert [m.to for m in outgoing] == ["all"]
    agent.on_result(session.submit_action(action))
    agent.act(session.get_observation(), session.list_legal_actions(), [])
    next_message = client.requests[1]["messages"][0]["content"]
    assert "<harness_notices>" in next_message
    assert '"hi bob" was NOT sent' in next_message and "yourself" in next_message


def test_offer_example_in_system_prompt_is_a_valid_action() -> None:
    import json
    import re

    from bohnanza.agents.claude_prompts import build_system_prompt
    from bohnanza.engine.actions import ACTION_ADAPTER, ProposeOffer

    prompt = build_system_prompt(GameConfig())
    match = re.search(r"  (\{\"type\": \"ProposeOffer\".*\})\n", prompt)
    assert match is not None
    assert isinstance(ACTION_ADAPTER.validate_python(json.loads(match.group(1))), ProposeOffer)
