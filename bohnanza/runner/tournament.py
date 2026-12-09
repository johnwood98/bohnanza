"""Tournament runner.

Every seed is played once per seat rotation of the lineup, so each agent plays each seat
equally often on the same deals. Games run in parallel processes. Each game is written
as one JSONL log (see `runner/logs.py`), and every game's outcome goes to
`results.jsonl`, with a summary in `summary.json`.

    uv run python -m bohnanza.runner.tournament --lineup heuristic,random,random,random \\
        --seeds 50 --workers 8

The milestone 2 gate (1,000 random-agent games, no engine errors, every game replays
exactly from its log file):

    uv run python -m bohnanza.runner.tournament --lineup random,random,random,random \\
        --seeds 250 --verify-replay
"""

from __future__ import annotations

import argparse
import math
import os
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from bohnanza.agents.base import Agent
from bohnanza.agents.heuristic import HeuristicAgent
from bohnanza.agents.random import RandomAgent
from bohnanza.engine.config import GameConfig
from bohnanza.engine.events import EventType
from bohnanza.engine.replay import replay_matches
from bohnanza.runner.game_runner import GameOutcome, GameRunner
from bohnanza.runner.logs import read_game_log, write_game_log

AGENTS: dict[str, Callable[[str], Agent]] = {
    "random": RandomAgent,
    "heuristic": HeuristicAgent,
}


class GameJob(BaseModel):
    game_id: str
    seed: int
    seats: list[str]
    rotation: int
    max_ticks: int = 5
    log_dir: str | None = None
    verify_replay: bool = False


def schedule(
    lineup: Sequence[str],
    seeds: Sequence[int],
    *,
    max_ticks: int = 5,
    log_dir: Path | None = None,
    verify_replay: bool = False,
) -> list[GameJob]:
    """One job per (seed, seat rotation)."""
    for name in lineup:
        if name not in AGENTS:
            raise ValueError(f"unknown agent '{name}'; known: {', '.join(AGENTS)}")
    n = len(lineup)
    jobs = []
    for seed in seeds:
        for r in range(n):
            seats = [lineup[(i - r) % n] for i in range(n)]
            jobs.append(
                GameJob(
                    game_id=f"seed{seed}-rot{r}",
                    seed=seed,
                    seats=seats,
                    rotation=r,
                    max_ticks=max_ticks,
                    log_dir=str(log_dir) if log_dir else None,
                    verify_replay=verify_replay,
                )
            )
    return jobs


def run_job(job: GameJob) -> GameOutcome:
    """Play one game. Never raises: an engine or agent crash is recorded as `error`."""
    outcome = GameOutcome(game_id=job.game_id, seed=job.seed, seats=job.seats)
    started = time.perf_counter()
    try:
        config = GameConfig(num_players=len(job.seats), max_ticks=job.max_ticks)
        agents = [
            AGENTS[name](f"{job.seed}:{job.rotation}:{seat}") for seat, name in enumerate(job.seats)
        ]
        runner = GameRunner(agents, config)
        table = runner.run(job.seed)
        game = table.game
        outcome.result = game.state.result
        outcome.turns = game.state.turn
        outcome.decisions = runner.decisions
        outcome.rejections = runner.rejections
        outcome.incidents = runner.incidents
        outcome.trades = sum(e.type is EventType.TRADE_EXECUTED for e in game.events)
        if job.log_dir:
            path = Path(job.log_dir) / "games" / f"{job.game_id}.jsonl"
            write_game_log(
                path,
                game_id=job.game_id,
                seed=job.seed,
                config=config,
                seats=job.seats,
                events=table.log,
            )
            outcome.log_path = str(path)
            if job.verify_replay:
                _, rec = read_game_log(path)  # replay from the file, not from memory
                outcome.replay_ok = replay_matches(rec, game)
        elif job.verify_replay:
            from bohnanza.engine.replay import record

            outcome.replay_ok = replay_matches(record(game, table.log), game)
    except Exception:
        outcome.error = traceback.format_exc()
    outcome.duration_s = time.perf_counter() - started
    return outcome


# ---------------------------------------------------------------- summary


class AgentStats(BaseModel):
    agent: str
    games: int  # seat-games: an agent filling two seats in one game counts twice
    wins: int
    win_rate: float
    win_rate_ci: tuple[float, float]
    mean_coins: float
    mean_coins_ci: tuple[float, float]


class Summary(BaseModel):
    lineup: list[str]
    games: int
    errors: int
    replay_checked: int
    replay_failures: int
    incidents: int
    rejections: int
    mean_trades_per_game: float
    agents: list[AgentStats]


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_ci(values: Sequence[float], z: float = 1.96) -> tuple[float, tuple[float, float]]:
    """Mean with a normal-approximation 95% interval. Games share seeds and tables, so
    treat this as approximate."""
    n = len(values)
    if n == 0:
        return 0.0, (0.0, 0.0)
    mean = sum(values) / n
    if n == 1:
        return mean, (mean, mean)
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    half = z * math.sqrt(var / n)
    return mean, (mean - half, mean + half)


def summarize(lineup: Sequence[str], outcomes: Sequence[GameOutcome]) -> Summary:
    ok = [o for o in outcomes if o.error is None and o.result is not None]
    per_agent: dict[str, list[tuple[bool, int]]] = {name: [] for name in dict.fromkeys(lineup)}
    for o in ok:
        assert o.result is not None
        for seat, name in enumerate(o.seats):
            per_agent[name].append((o.result.winner == seat, o.result.coins[seat]))
    stats = []
    for name, rows in per_agent.items():
        wins = sum(won for won, _ in rows)
        mean, ci = mean_ci([float(c) for _, c in rows])
        stats.append(
            AgentStats(
                agent=name,
                games=len(rows),
                wins=wins,
                win_rate=wins / len(rows) if rows else 0.0,
                win_rate_ci=wilson(wins, len(rows)),
                mean_coins=mean,
                mean_coins_ci=ci,
            )
        )
    checked = [o for o in outcomes if o.replay_ok is not None]
    return Summary(
        lineup=list(lineup),
        games=len(outcomes),
        errors=sum(o.error is not None for o in outcomes),
        replay_checked=len(checked),
        replay_failures=sum(o.replay_ok is False for o in checked),
        incidents=sum(len(o.incidents) for o in ok),
        rejections=sum(o.rejections for o in ok),
        mean_trades_per_game=sum(o.trades for o in ok) / len(ok) if ok else 0.0,
        agents=stats,
    )


def format_summary(summary: Summary) -> str:
    lines = [
        f"Lineup: {', '.join(summary.lineup)}",
        f"Games: {summary.games}   errors: {summary.errors}   "
        f"replay checked: {summary.replay_checked} (failures: {summary.replay_failures})",
        f"Rejected actions: {summary.rejections}   fallback incidents: {summary.incidents}   "
        f"trades per game: {summary.mean_trades_per_game:.1f}",
        "",
        f"{'agent':<12}{'seat-games':>11}{'win rate':>10}{'95% CI':>17}"
        f"{'mean coins':>12}{'95% CI':>17}",
    ]
    for a in summary.agents:
        lines.append(
            f"{a.agent:<12}{a.games:>11}{a.win_rate:>10.3f}"
            f"{f'[{a.win_rate_ci[0]:.3f}, {a.win_rate_ci[1]:.3f}]':>17}"
            f"{a.mean_coins:>12.2f}"
            f"{f'[{a.mean_coins_ci[0]:.2f}, {a.mean_coins_ci[1]:.2f}]':>17}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------- run


def run_tournament(jobs: Sequence[GameJob], workers: int = 1) -> list[GameOutcome]:
    if workers <= 1:
        return [run_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_job, jobs, chunksize=4))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Bohnanza tournament.")
    parser.add_argument(
        "--lineup",
        default="heuristic,random,random,random",
        help=f"comma-separated agents, one per seat ({', '.join(AGENTS)})",
    )
    parser.add_argument("--seeds", type=int, default=25, help="number of seeds")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--max-ticks", type=int, default=5)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--log-dir", type=Path, default=None, help="default: logs/<timestamp>-<lineup>"
    )
    parser.add_argument("--no-logs", action="store_true", help="don't write game logs")
    parser.add_argument(
        "--verify-replay",
        action="store_true",
        help="replay every game from its log file and compare",
    )
    args = parser.parse_args(argv)

    lineup = [name.strip() for name in args.lineup.split(",") if name.strip()]
    log_dir: Path | None = None
    if not args.no_logs:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        log_dir = args.log_dir or Path("logs") / f"{stamp}-{'-'.join(lineup)}"
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    jobs = schedule(
        lineup, seeds, max_ticks=args.max_ticks, log_dir=log_dir, verify_replay=args.verify_replay
    )

    started = time.perf_counter()
    outcomes = run_tournament(jobs, workers=args.workers)
    elapsed = time.perf_counter() - started
    summary = summarize(lineup, outcomes)

    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
            for o in outcomes:
                fh.write(o.model_dump_json() + "\n")
        (log_dir / "summary.json").write_text(summary.model_dump_json(indent=2))
    print(format_summary(summary))
    print(
        f"\n{len(jobs)} games in {elapsed:.1f}s with {args.workers} workers"
        + (f"; logs in {log_dir}" if log_dir else "")
    )
    for o in outcomes:
        if o.error:
            print(f"\nERROR in {o.game_id}:\n{o.error}")
            break
    failed = summary.errors or summary.replay_failures
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
