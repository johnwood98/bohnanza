"""GameRunner, JSONL logs and the tournament runner."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from bohnanza.agents.base import Agent, OutgoingMessage
from bohnanza.agents.random import RandomAgent
from bohnanza.api.session import ChatMessageView, Observation
from bohnanza.engine.actions import Action, Harvest, LegalActions
from bohnanza.engine.replay import replay_matches
from bohnanza.runner import tournament
from bohnanza.runner.game_runner import GameRunner, GameStalled, play_game
from bohnanza.runner.logs import read_game_log, write_game_log
from bohnanza.runner.tournament import (
    GameJob,
    run_job,
    run_tournament,
    schedule,
    summarize,
    wilson,
)


class AlwaysIllegal:
    """Submits an impossible action every time, to exercise the runner's fallback."""

    def act(
        self,
        observation: Observation,
        legal_actions: LegalActions,
        new_messages: list[ChatMessageView],
    ) -> tuple[Action, list[OutgoingMessage]]:
        return Harvest(field=9), []


class Chatty(RandomAgent):
    def act(
        self,
        observation: Observation,
        legal_actions: LegalActions,
        new_messages: list[ChatMessageView],
    ) -> tuple[Action, list[OutgoingMessage]]:
        action, _ = super().act(observation, legal_actions, new_messages)
        return action, [OutgoingMessage(to="all", text="hello")]


def test_runner_falls_back_after_three_rejections_and_logs_incidents() -> None:
    agents: list[Agent] = [AlwaysIllegal(), RandomAgent(1), RandomAgent(2), RandomAgent(3)]
    runner = GameRunner(agents)
    table = runner.run(seed=4)
    assert table.game.is_over
    assert runner.incidents
    assert all(i.seat == 0 and i.kind == "fallback" for i in runner.incidents)
    assert runner.rejections == 3 * len(runner.incidents)


def test_runner_raises_when_game_does_not_finish() -> None:
    with pytest.raises(GameStalled):
        play_game(1, [RandomAgent(i) for i in range(4)], max_decisions=10)


def test_chat_goes_into_the_log_and_replays() -> None:
    from bohnanza.engine.events import EventType
    from bohnanza.engine.replay import record

    agents = [Chatty(0), RandomAgent(1), RandomAgent(2), RandomAgent(3)]
    table = GameRunner(agents).run(seed=2)
    assert any(e.type is EventType.CHAT_MESSAGE for e in table.log)
    assert replay_matches(record(table.game, table.log), table.game)


def test_jsonl_log_round_trips_and_replays(tmp_path: Path) -> None:
    table = play_game(3, [RandomAgent(i) for i in range(4)])
    game = table.game
    path = tmp_path / "g.jsonl"
    write_game_log(
        path,
        game_id="g",
        seed=3,
        config=game.state.config,
        seats=["random"] * 4,
        events=table.log,
    )
    lines = path.read_text().splitlines()
    assert len(lines) == 1 + len(table.log)
    header, rec = read_game_log(path)
    assert header["kind"] == "header"
    assert header["seed"] == 3
    assert header["seats"] == ["random"] * 4
    assert rec.events == table.log
    assert replay_matches(rec, game)


def test_schedule_rotates_every_agent_through_every_seat() -> None:
    jobs = schedule(["heuristic", "random", "random", "random"], seeds=[0, 1])
    assert len(jobs) == 8
    seats_of_heuristic = Counter(j.seats.index("heuristic") for j in jobs)
    assert seats_of_heuristic == {0: 2, 1: 2, 2: 2, 3: 2}
    assert {j.seed for j in jobs} == {0, 1}


def test_schedule_rejects_unknown_agents() -> None:
    with pytest.raises(ValueError, match="unknown agent"):
        schedule(["random", "nobody", "random", "random"], seeds=[0])


def test_run_job_records_crashes_instead_of_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(seed: str) -> RandomAgent:
        raise RuntimeError("agent exploded")

    monkeypatch.setitem(tournament.AGENTS, "boom", boom)
    outcome = run_job(GameJob(game_id="x", seed=0, seats=["boom"] * 4, rotation=0))
    assert outcome.error is not None
    assert "agent exploded" in outcome.error


def test_tournament_writes_logs_and_summarizes(tmp_path: Path) -> None:
    lineup = ["heuristic", "random", "random", "random"]
    jobs = schedule(lineup, seeds=[0], log_dir=tmp_path, verify_replay=True)
    outcomes, _ = run_tournament(jobs, workers=1)
    assert all(o.error is None and o.replay_ok for o in outcomes)
    assert len(list((tmp_path / "games").glob("*.jsonl"))) == 4
    summary = summarize(lineup, outcomes)
    assert summary.games == 4
    assert summary.errors == 0
    by_name = {a.agent: a for a in summary.agents}
    assert by_name["heuristic"].games == 4
    assert by_name["random"].games == 12
    assert by_name["heuristic"].wins + by_name["random"].wins == 4


def test_tournament_cli_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = tournament.main(
        [
            "--lineup",
            "random,random,random,random",
            "--seeds",
            "1",
            "--workers",
            "1",
            "--log-dir",
            str(tmp_path),
            "--verify-replay",
        ]
    )
    assert code == 0
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "results.jsonl").exists()
    assert "errors: 0" in capsys.readouterr().out


def test_wilson_interval() -> None:
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.404, abs=1e-3)
    assert hi == pytest.approx(0.596, abs=1e-3)
    assert wilson(0, 0) == (0.0, 0.0)
    assert wilson(10, 10)[1] == 1.0


# --- Claude seats (through the fake model; never the real API) --------------


def test_fake_claude_game_writes_a_trace_and_usage(tmp_path: Path) -> None:
    import json

    lineup = ["fake-claude", "heuristic", "heuristic", "heuristic"]
    jobs = schedule(lineup, seeds=[0], log_dir=tmp_path, rotations=1, verify_replay=True)
    outcomes, skipped = run_tournament(jobs, workers=1)
    assert skipped == 0 and len(outcomes) == 1
    o = outcomes[0]
    assert o.error is None and o.invalid is None and o.replay_ok
    assert o.llm is not None and o.llm.api_calls >= o.llm.decisions > 0
    assert o.trace_path is not None
    lines = [json.loads(line) for line in Path(o.trace_path).read_text().splitlines()]
    assert lines[0]["kind"] == "header" and "Bohnanza" in lines[0]["system_prompt"]
    assert sum(line["kind"] == "call" for line in lines) == o.llm.api_calls
    summary = summarize(lineup, outcomes)
    assert summary.llm is not None and summary.llm.cache_hit_rate > 0.5


def test_game_cost_cap_stops_the_game_and_marks_it_invalid(tmp_path: Path) -> None:
    lineup = ["fake-claude", "heuristic", "heuristic", "heuristic"]
    jobs = schedule(lineup, seeds=[0], log_dir=tmp_path, rotations=1, game_cap_usd=0.001)
    outcomes, _ = run_tournament(jobs, workers=1)
    o = outcomes[0]
    assert o.error is None and o.invalid is not None and "cost cap" in o.invalid
    assert o.result is None and o.log_path is not None  # partial game still logged
    assert summarize(lineup, outcomes).invalid == 1


def test_tournament_cost_cap_stops_starting_games() -> None:
    lineup = ["fake-claude", "heuristic", "heuristic", "heuristic"]
    jobs = schedule(lineup, seeds=[0, 1, 2], rotations=1)
    outcomes, skipped = run_tournament(jobs, workers=1, max_cost_usd=0.000001)
    assert len(outcomes) == 1 and skipped == 2


def test_analyze_reads_game_logs_and_agent_traces(tmp_path: Path) -> None:
    from bohnanza.runner.analyze import analyze_run, format_report

    lineup = ["fake-claude", "heuristic", "heuristic", "heuristic"]
    outcomes, _ = run_tournament(schedule(lineup, seeds=[0], log_dir=tmp_path, rotations=1))
    stats = analyze_run(tmp_path)
    assert stats.games == 1
    claude, heuristic = stats.agents["fake-claude"], stats.agents["heuristic"]
    assert claude.llm and not heuristic.llm
    assert heuristic.seat_games == 3 and claude.seat_games == 1
    result = outcomes[0].result
    assert result is not None
    assert claude.coins == result.coins[0]
    assert claude.api_calls == outcomes[0].llm.api_calls if outcomes[0].llm else False
    assert heuristic.offers_proposed > 0
    assert "coins / game" in format_report([stats])
