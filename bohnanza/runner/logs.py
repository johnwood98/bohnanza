"""JSONL game logs: one file per game.

Line 1 is a header (`"kind": "header"`) with the game id, seed, config and seat names.
Every following line is one event, exactly as the engine wrote it plus the session's
timestamp. The header carries the seed, so a log file alone is enough to replay the game.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bohnanza.engine.config import GameConfig
from bohnanza.engine.events import Event
from bohnanza.engine.replay import GameRecord

LOG_FORMAT_VERSION = 1


def write_game_log(
    path: Path,
    *,
    game_id: str,
    seed: int,
    config: GameConfig,
    seats: Sequence[str],
    events: Sequence[Event],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {
        "kind": "header",
        "format_version": LOG_FORMAT_VERSION,
        "game_id": game_id,
        "seed": seed,
        "config": config.model_dump(mode="json"),
        "seats": list(seats),
    }
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        for event in events:
            fh.write(event.model_dump_json() + "\n")


def read_game_log(path: Path) -> tuple[dict[str, Any], GameRecord]:
    """Return the header and a replayable record."""
    with path.open(encoding="utf-8") as fh:
        header = json.loads(fh.readline())
        if header.get("kind") != "header":
            raise ValueError(f"{path}: first line is not a header")
        events = [Event.model_validate_json(line) for line in fh if line.strip()]
    record = GameRecord(
        seed=header["seed"],
        config=GameConfig.model_validate(header["config"]),
        events=events,
    )
    return header, record
