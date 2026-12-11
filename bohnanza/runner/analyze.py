"""Analyse finished games: how each agent played, and what the LLM seats cost.

    uv run python -m bohnanza.runner.analyze logs/first-claude-game
    uv run python -m bohnanza.runner.analyze logs/first-claude-game logs/claude-prompt-v2

Reads every game log in `<run>/games/*.jsonl` (and the agent traces next to them) and
reports per agent: coins and wins, harvest efficiency, trading activity and chat, plus
API usage for LLM seats. Several runs are shown side by side. Everything comes from the
logs, so it works on any past run without replaying anything.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class SeatStats(BaseModel):
    """One agent's numbers, summed over every seat-game it played in a run."""

    agent: str
    seat_games: int = 0
    wins: int = 0
    coins: int = 0
    harvests: int = 0  # chosen or forced during play (not the final game-end harvest)
    zero_coin_harvests: int = 0
    harvest_coins: int = 0
    offers_proposed: int = 0
    offers_accepted: int = 0  # AcceptOffer actions taken
    offers_rejected: int = 0  # RejectOffer actions taken
    trades: int = 0  # executed trades this agent was part of
    cards_in: int = 0
    cards_out: int = 0
    passes: int = 0
    still_discussing_passes: int = 0
    chat_delivered: int = 0
    # LLM seats only (from the agent trace)
    llm: bool = False
    decisions: int = 0
    api_calls: int = 0
    cost_usd: float = 0.0
    latencies_ms: list[float] = Field(default_factory=list)
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    chat_attempted: int = 0
    notes_updates: int = 0
    think_uses: int = 0
    engine_rejections: int = 0
    invalid_actions: int = 0
    no_action_replies: int = 0
    fallbacks: int = 0
    prompt_versions: list[int] = Field(default_factory=list)

    # ---- derived
    def per_game(self, value: float) -> float:
        return value / self.seat_games if self.seat_games else 0.0

    @property
    def coins_per_harvest(self) -> float:
        return self.harvest_coins / self.harvests if self.harvests else 0.0

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_read_tokens + self.cache_write_tokens + self.input_tokens
        return self.cache_read_tokens / total if total else 0.0

    def latency(self, q: float) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


class RunStats(BaseModel):
    run: str
    games: int
    agents: dict[str, SeatStats]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def analyze_game(
    log: list[dict[str, Any]], trace: list[dict[str, Any]] | None, into: dict[str, SeatStats]
) -> None:
    header, events = log[0], log[1:]
    seats: list[str] = header["seats"]
    stats = [into.setdefault(name, SeatStats(agent=name)) for name in seats]
    for s in stats:
        s.seat_games += 1

    for e in events:
        p = e["payload"]
        actor: int = e["actor"] if e.get("actor") is not None else -1
        match e["type"]:
            case "GameEnded":
                for seat, coins in enumerate(p["coins"]):
                    stats[seat].coins += coins
                stats[p["winner"]].wins += 1
            case "FieldHarvested" if p["reason"] != "game_end":
                s = stats[p["player"]]
                s.harvests += 1
                s.harvest_coins += p["coins"]
                s.zero_coin_harvests += p["coins"] == 0
            case "OfferProposed":
                stats[actor].offers_proposed += 1
            case "TradeExecuted":
                involved = set()
                for t in p["transfers"]:
                    stats[t["from"]].cards_out += 1
                    stats[t["to"]].cards_in += 1
                    involved |= {t["from"], t["to"]}
                for seat in involved:
                    stats[seat].trades += 1
            case "ChatMessage":
                stats[actor].chat_delivered += 1
            case "ActionAccepted":
                action = p["action"]
                s = stats[actor]
                if action["type"] == "AcceptOffer":
                    s.offers_accepted += 1
                elif action["type"] == "RejectOffer":
                    s.offers_rejected += 1
                elif action["type"] == "Pass":
                    s.passes += 1
                    s.still_discussing_passes += bool(action.get("still_discussing"))
            case "ActionRejected" if 0 <= actor < len(stats):
                stats[actor].engine_rejections += 1

    for line in trace or []:
        s = stats[line["seat"]]
        s.llm = True
        match line["kind"]:
            case "header":
                version = line.get("prompt_version", 1)
                if version not in s.prompt_versions:
                    s.prompt_versions.append(version)
            case "call":
                s.api_calls += 1
                s.cost_usd += line.get("cost_usd") or 0.0
                s.latencies_ms.append(line["latency_ms"])
                usage = line.get("usage") or {}
                s.input_tokens += usage.get("input_tokens") or 0
                s.cache_read_tokens += usage.get("cache_read_input_tokens") or 0
                s.cache_write_tokens += usage.get("cache_creation_input_tokens") or 0
                s.output_tokens += usage.get("output_tokens") or 0
                s.no_action_replies += line["outcome"] == "no_action"
                if line["call"] == 1:
                    s.decisions += 1
                sent = line.get("sent") or []
                if sent and sent[0].startswith("INVALID_ACTION"):
                    s.invalid_actions += 1
                for call in line["tool_calls"]:
                    s.chat_attempted += call["name"] == "send_message"
                    s.notes_updates += call["name"] == "update_notes"
                    s.think_uses += call["name"] == "think"
            case "fallback":
                s.fallbacks += 1


def analyze_run(run_dir: Path) -> RunStats:
    agents: dict[str, SeatStats] = {}
    logs = sorted(
        p for p in (run_dir / "games").glob("*.jsonl") if not p.name.endswith(".agent.jsonl")
    )
    games = 0
    for path in logs:
        log = _read_jsonl(path)
        if not any(e.get("type") == "GameEnded" for e in log[1:]):
            continue  # stopped early (e.g. cost cap): left out, like the tournament does
        trace_path = path.with_name(path.stem + ".agent.jsonl")
        trace = _read_jsonl(trace_path) if trace_path.exists() else None
        analyze_game(log, trace, agents)
        games += 1
    return RunStats(run=run_dir.name, games=games, agents=agents)


# ----------------------------------------------------------------- report

ROWS: list[tuple[str, str]] = [
    ("seat-games", "seat_games"),
    ("win rate", "win_rate"),
    ("coins / game", "coins_pg"),
    ("harvests / game", "harvests_pg"),
    ("  zero-coin share", "zero_share"),
    ("  coins / harvest", "cph"),
    ("offers proposed / game", "proposed_pg"),
    ("offers accepted / game", "accepted_pg"),
    ("offers rejected / game", "rejected_pg"),
    ("trades / game", "trades_pg"),
    ("cards in / out per game", "cards"),
    ("passes still-discussing", "sd_share"),
    ("chat delivered / game", "chat_pg"),
]
LLM_ROWS: list[tuple[str, str]] = [
    ("prompt version", "versions"),
    ("decisions / game", "decisions_pg"),
    ("API calls / decision", "calls_per_decision"),
    ("cost / game", "cost_pg"),
    ("latency p50 / p95", "latency"),
    ("cache hit rate", "cache"),
    ("output tokens / call", "out_per_call"),
    ("chat attempted / delivered", "chat"),
    ("notes updated (of decisions)", "notes_share"),
    ("think uses / game", "think_pg"),
    ("rejected / invalid actions", "rejections"),
    ("no-action replies, fallbacks", "fallbacks"),
]


def _cell(s: SeatStats, key: str) -> str:
    g = s.per_game
    match key:
        case "seat_games":
            return str(s.seat_games)
        case "win_rate":
            return f"{s.wins / s.seat_games:.0%}" if s.seat_games else "-"
        case "coins_pg":
            return f"{g(s.coins):.1f}"
        case "harvests_pg":
            return f"{g(s.harvests):.1f}"
        case "zero_share":
            return f"{s.zero_coin_harvests / s.harvests:.0%}" if s.harvests else "-"
        case "cph":
            return f"{s.coins_per_harvest:.2f}"
        case "proposed_pg":
            return f"{g(s.offers_proposed):.1f}"
        case "accepted_pg":
            return f"{g(s.offers_accepted):.1f}"
        case "rejected_pg":
            return f"{g(s.offers_rejected):.1f}"
        case "trades_pg":
            return f"{g(s.trades):.1f}"
        case "cards":
            return f"{g(s.cards_in):.1f} / {g(s.cards_out):.1f}"
        case "sd_share":
            return f"{s.still_discussing_passes / s.passes:.0%}" if s.passes else "-"
        case "chat_pg":
            return f"{g(s.chat_delivered):.1f}"
        case "versions":
            return ",".join(map(str, sorted(s.prompt_versions))) or "-"
        case "decisions_pg":
            return f"{g(s.decisions):.0f}"
        case "calls_per_decision":
            return f"{s.api_calls / s.decisions:.2f}" if s.decisions else "-"
        case "cost_pg":
            return f"${g(s.cost_usd):.3f}"
        case "latency":
            return f"{s.latency(0.5) / 1000:.1f}s / {s.latency(0.95) / 1000:.1f}s"
        case "cache":
            return f"{s.cache_hit_rate:.0%}"
        case "out_per_call":
            return f"{s.output_tokens / s.api_calls:.0f}" if s.api_calls else "-"
        case "chat":
            return f"{s.chat_attempted} / {s.chat_delivered}"
        case "notes_share":
            return f"{s.notes_updates / s.decisions:.0%}" if s.decisions else "-"
        case "think_pg":
            return f"{g(s.think_uses):.1f}"
        case "rejections":
            return f"{s.engine_rejections} / {s.invalid_actions}"
        case "fallbacks":
            return f"{s.no_action_replies}, {s.fallbacks}"
    raise KeyError(key)


def format_report(runs: Sequence[RunStats]) -> str:
    """Runs side by side: one column per (run, agent), the run's name on the top row."""
    columns: list[tuple[str, str, SeatStats]] = []
    for i, run in enumerate(runs, 1):
        for name, s in sorted(run.agents.items(), key=lambda kv: (not kv[1].llm, kv[0])):
            columns.append((f"run {i}" if len(runs) > 1 else "", name, s))
    width = max(16, *(len(name) + 2 for _, name, _ in columns))

    def row(title: str, cells: Sequence[str]) -> str:
        return f"{title:<30}" + "".join(f"{c:>{width}}" for c in cells)

    lines = [f"run {i}: {run.run} ({run.games} finished games)" for i, run in enumerate(runs, 1)]
    lines.append("")
    if len(runs) > 1:
        lines.append(row("", [tag for tag, _, _ in columns]))
    lines.append(row("", [name for _, name, _ in columns]))
    for title, key in ROWS:
        lines.append(row(title, [_cell(s, key) for _, _, s in columns]))
    if any(s.llm for _, _, s in columns):
        lines.append("")
        for title, key in LLM_ROWS:
            lines.append(row(title, [_cell(s, key) if s.llm else "" for _, _, s in columns]))
    return "\n".join(line.rstrip() for line in lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse finished Bohnanza runs.")
    parser.add_argument("runs", nargs="+", type=Path, help="run directories (with games/)")
    parser.add_argument("--json", action="store_true", help="print the raw stats as JSON")
    args = parser.parse_args(argv)
    runs = [analyze_run(path) for path in args.runs]
    if args.json:
        print(
            json.dumps(
                [
                    r.model_dump(mode="json", exclude={"agents": {"__all__": {"latencies_ms"}}})
                    for r in runs
                ],
                indent=2,
            )
        )
    else:
        print(format_report(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
