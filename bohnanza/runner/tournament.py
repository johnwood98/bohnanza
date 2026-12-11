"""Tournament runner.

Every seed is played once per seat rotation of the lineup, so each agent plays each seat
equally often on the same deals. Games run in parallel processes. Each game is written
as one JSONL log (see `runner/logs.py`), and every game's outcome goes to
`results.jsonl`, with a summary in `summary.json`.

    uv run python -m bohnanza.runner.tournament --lineup heuristic,random,random,random \\
        --seeds 50 --workers 8

A game with Claude (needs `ant auth login` or ANTHROPIC_API_KEY; spending is capped at
$1 per game and `--max-cost`, default $5, per tournament). One game, one rotation:

    uv run python -m bohnanza.runner.tournament --lineup claude,heuristic,heuristic,heuristic \
        --seeds 1 --rotations 1 --workers 1

`fake-claude` runs the same agent code against a fake model, for free.

The milestone 2 gate (1,000 random-agent games, no engine errors, every game replays
exactly from its log file):

    uv run python -m bohnanza.runner.tournament --lineup random,random,random,random \\
        --seeds 250 --verify-replay
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from bohnanza.agents.base import Agent
from bohnanza.agents.claude_agent import DEFAULT_MODEL, BudgetExceeded, ClaudeAgent, GameBudget
from bohnanza.agents.claude_prompts import STRATEGY_TEXT
from bohnanza.agents.fake_claude import RuleFollowingClient
from bohnanza.agents.heuristic import HeuristicAgent
from bohnanza.agents.random import RandomAgent
from bohnanza.engine.config import GameConfig
from bohnanza.engine.events import EventType
from bohnanza.engine.replay import replay_matches
from bohnanza.runner.agent_trace import TraceWriter, usage_totals
from bohnanza.runner.game_runner import GameOutcome, GameRunner
from bohnanza.runner.logs import read_game_log, write_game_log

AGENTS: dict[str, Callable[[str], Agent]] = {
    "random": RandomAgent,
    "heuristic": HeuristicAgent,
}
LLM_AGENTS = ("claude", "fake-claude")
KNOWN_AGENTS = (*AGENTS, *LLM_AGENTS)
MAX_API_ERROR_FALLBACKS = 3  # more than this in one game marks it invalid


class GameJob(BaseModel):
    game_id: str
    seed: int
    seats: list[str]
    rotation: int
    max_ticks: int = 8
    log_dir: str | None = None
    verify_replay: bool = False
    model: str = DEFAULT_MODEL
    effort: str | None = None
    game_cap_usd: float = 1.0
    live: bool = False
    strategy: str | None = None


def schedule(
    lineup: Sequence[str],
    seeds: Sequence[int],
    *,
    max_ticks: int = 8,
    log_dir: Path | None = None,
    verify_replay: bool = False,
    rotations: int | None = None,
    model: str = DEFAULT_MODEL,
    effort: str | None = None,
    game_cap_usd: float = 1.0,
    live: bool = False,
    strategy: str | None = None,
) -> list[GameJob]:
    """One job per (seed, seat rotation); `rotations` limits how many rotations per seed.
    The remaining options only matter for Claude seats."""
    for name in lineup:
        if name not in KNOWN_AGENTS:
            raise ValueError(f"unknown agent '{name}'; known: {', '.join(KNOWN_AGENTS)}")
    n = len(lineup)
    jobs = []
    for seed in seeds:
        for r in range(min(n, rotations or n)):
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
                    model=model,
                    effort=effort,
                    game_cap_usd=game_cap_usd,
                    live=live,
                    strategy=strategy,
                )
            )
    return jobs


def _make_agents(
    job: GameJob, trace: TraceWriter | None, budget: GameBudget
) -> tuple[list[Agent], list[ClaudeAgent]]:
    agents: list[Agent] = []
    llm_agents: list[ClaudeAgent] = []
    for seat, name in enumerate(job.seats):
        seed = f"{job.seed}:{job.rotation}:{seat}"
        if name in LLM_AGENTS:
            client = RuleFollowingClient(seed) if name == "fake-claude" else None
            agent = ClaudeAgent(
                client, job.model, effort=job.effort, strategy=job.strategy, budget=budget
            )
            if trace is not None:
                trace.attach(agent)
            agents.append(agent)
            llm_agents.append(agent)
        else:
            agents.append(AGENTS[name](seed))
    return agents, llm_agents


def run_job(job: GameJob) -> GameOutcome:
    """Play one game. Never raises: an engine or agent crash is recorded as `error`, and a
    game that hits its cost cap or has too many API failures is marked `invalid`."""
    outcome = GameOutcome(game_id=job.game_id, seed=job.seed, seats=job.seats)
    started = time.perf_counter()
    games_dir = Path(job.log_dir) / "games" if job.log_dir else None
    trace: TraceWriter | None = None
    llm_agents: list[ClaudeAgent] = []
    try:
        config = GameConfig(num_players=len(job.seats), max_ticks=job.max_ticks)
        if any(name in LLM_AGENTS for name in job.seats):
            trace_path = games_dir / f"{job.game_id}.agent.jsonl" if games_dir else None
            trace = TraceWriter(trace_path, job.game_id, live=sys.stdout if job.live else None)
            outcome.trace_path = str(trace_path) if trace_path else None
        agents, llm_agents = _make_agents(job, trace, GameBudget(job.game_cap_usd))
        runner = GameRunner(agents, config)
        try:
            table = runner.run(job.seed)
        except BudgetExceeded as exc:
            outcome.invalid = str(exc)
            assert runner.table is not None
            table = runner.table  # keep the partial game's log
        game = table.game
        outcome.result = game.state.result
        outcome.turns = game.state.turn
        outcome.decisions = runner.decisions
        outcome.rejections = runner.rejections
        outcome.incidents = runner.incidents
        outcome.trades = sum(e.type is EventType.TRADE_EXECUTED for e in game.events)
        if games_dir is not None:
            path = games_dir / f"{job.game_id}.jsonl"
            write_game_log(
                path,
                game_id=job.game_id,
                seed=job.seed,
                config=config,
                seats=job.seats,
                events=table.log,
            )
            outcome.log_path = str(path)
            if job.verify_replay and outcome.invalid is None:
                _, rec = read_game_log(path)  # replay from the file, not from memory
                outcome.replay_ok = replay_matches(rec, game)
        elif job.verify_replay and outcome.invalid is None:
            from bohnanza.engine.replay import record

            outcome.replay_ok = replay_matches(record(game, table.log), game)
    except Exception:
        outcome.error = traceback.format_exc()
    finally:
        if trace is not None:
            trace.close()
    if llm_agents:
        outcome.llm = usage_totals(llm_agents)
        if outcome.invalid is None and outcome.llm.api_error_fallbacks > MAX_API_ERROR_FALLBACKS:
            outcome.invalid = (
                f"{outcome.llm.api_error_fallbacks} decisions fell back because of API errors"
            )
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
    invalid: int = 0  # finished or stopped games left out of the statistics
    skipped: int = 0  # games never started because the tournament cost cap was reached
    llm: LLMSummary | None = None


class LLMSummary(BaseModel):
    total_cost_usd: float
    cost_per_game_usd: float
    api_calls: int
    calls_per_decision: float
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    cache_hit_rate: float  # share of input tokens read from the cache
    latency_p50_ms: float
    latency_p95_ms: float
    notes_updates_per_decision: float
    api_error_fallbacks: int
    call_cap_fallbacks: int


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarize_llm(outcomes: Sequence[GameOutcome]) -> LLMSummary | None:
    usages = [o.llm for o in outcomes if o.llm is not None]
    if not usages:
        return None
    calls = sum(u.api_calls for u in usages)
    decisions = sum(u.decisions for u in usages) or 1
    read = sum(u.cache_read_tokens for u in usages)
    write = sum(u.cache_write_tokens for u in usages)
    fresh = sum(u.input_tokens for u in usages)
    latencies = [ms for u in usages for ms in u.latencies_ms]
    total = sum(u.cost_usd for u in usages)
    return LLMSummary(
        total_cost_usd=total,
        cost_per_game_usd=total / len(usages),
        api_calls=calls,
        calls_per_decision=calls / decisions,
        input_tokens=fresh,
        cache_read_tokens=read,
        cache_write_tokens=write,
        output_tokens=sum(u.output_tokens for u in usages),
        cache_hit_rate=read / (read + write + fresh) if read + write + fresh else 0.0,
        latency_p50_ms=percentile(latencies, 0.50),
        latency_p95_ms=percentile(latencies, 0.95),
        notes_updates_per_decision=sum(u.notes_updates for u in usages) / decisions,
        api_error_fallbacks=sum(u.api_error_fallbacks for u in usages),
        call_cap_fallbacks=sum(u.call_cap_fallbacks for u in usages),
    )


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


def summarize(lineup: Sequence[str], outcomes: Sequence[GameOutcome], skipped: int = 0) -> Summary:
    ok = [o for o in outcomes if o.error is None and o.invalid is None and o.result is not None]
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
        invalid=sum(o.invalid is not None for o in outcomes),
        skipped=skipped,
        llm=summarize_llm(outcomes),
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
    if summary.invalid or summary.skipped:
        lines.append(
            f"\nLeft out: {summary.invalid} invalid games; "
            f"{summary.skipped} games not started (cost cap)"
        )
    if (m := summary.llm) is not None:
        lines += [
            "",
            f"LLM: ${m.total_cost_usd:.4f} total, ${m.cost_per_game_usd:.4f} per game; "
            f"{m.api_calls} calls ({m.calls_per_decision:.2f} per decision)",
            f"     tokens: {m.input_tokens} fresh in, {m.cache_read_tokens} cache read, "
            f"{m.cache_write_tokens} cache write, {m.output_tokens} out; "
            f"cache hit rate {m.cache_hit_rate:.0%}",
            f"     latency per call: p50 {m.latency_p50_ms / 1000:.1f}s, "
            f"p95 {m.latency_p95_ms / 1000:.1f}s; notes updated on "
            f"{m.notes_updates_per_decision:.0%} of decisions; fallbacks: "
            f"{m.api_error_fallbacks} API error, {m.call_cap_fallbacks} call cap",
        ]
    return "\n".join(lines)


# ------------------------------------------------------------------- run


def _cost(o: GameOutcome) -> float:
    return o.llm.cost_usd if o.llm else 0.0


def run_tournament(
    jobs: Sequence[GameJob], workers: int = 1, max_cost_usd: float | None = None
) -> tuple[list[GameOutcome], int]:
    """Run the jobs; returns (outcomes, games skipped). Once spending reaches
    `max_cost_usd`, no new game starts; games already running finish."""
    pending = list(jobs)
    outcomes: list[GameOutcome] = []

    def over_budget() -> bool:
        return max_cost_usd is not None and sum(map(_cost, outcomes)) >= max_cost_usd

    if workers <= 1:
        while pending and not over_budget():
            outcomes.append(run_job(pending.pop(0)))
        return outcomes, len(pending)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running: set[Future[GameOutcome]] = set()
        while pending or running:
            while pending and len(running) < workers and not over_budget():
                running.add(pool.submit(run_job, pending.pop(0)))
            if not running:
                break
            done, running = wait(running, return_when=FIRST_COMPLETED)
            outcomes.extend(f.result() for f in done)
    order = {job.game_id: i for i, job in enumerate(jobs)}
    outcomes.sort(key=lambda o: order[o.game_id])
    return outcomes, len(pending)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Bohnanza tournament.")
    parser.add_argument(
        "--lineup",
        default="heuristic,random,random,random",
        help=f"comma-separated agents, one per seat ({', '.join(KNOWN_AGENTS)})",
    )
    parser.add_argument(
        "--rotations", type=int, default=None, help="seat rotations per seed (default: all)"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model for claude seats")
    parser.add_argument("--effort", default=None, help="low|medium|high|max (default: model's)")
    parser.add_argument(
        "--max-cost", type=float, default=5.0, help="tournament spending cap in USD (default 5)"
    )
    parser.add_argument(
        "--strategy",
        choices=["none", *STRATEGY_TEXT],
        default="none",
        help="strategy section in the Claude prompt (default: none)",
    )
    parser.add_argument("--game-cap", type=float, default=1.0, help="per-game cap in USD")
    parser.add_argument(
        "--quiet", action="store_true", help="don't print Claude's calls and thinking live"
    )
    parser.add_argument("--seeds", type=int, default=25, help="number of seeds")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--max-ticks", type=int, default=8)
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
        lineup,
        seeds,
        max_ticks=args.max_ticks,
        log_dir=log_dir,
        verify_replay=args.verify_replay,
        rotations=args.rotations,
        model=args.model,
        effort=args.effort,
        game_cap_usd=args.game_cap,
        live=not args.quiet,
        strategy=None if args.strategy == "none" else args.strategy,
    )

    started = time.perf_counter()
    outcomes, skipped = run_tournament(jobs, workers=args.workers, max_cost_usd=args.max_cost)
    elapsed = time.perf_counter() - started
    summary = summarize(lineup, outcomes, skipped)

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
