# Bohnanza Agent Harness

A deterministic Python harness where humans and LLM agents play Bohnanza, plus an
evaluation layer that measures how agents trade, negotiate and keep promises.

**The spec is `docs/SPEC.md`. It is the source of truth for rules and design.**
If code and spec disagree, or the spec is ambiguous, stop and ask. Don't guess, and
don't change a design decision without asking. Add new questions to the spec's
"Open questions" section.

## Stack
- Python 3.12, managed with `uv`
- Pydantic v2 for state, actions and events
- pytest + hypothesis for tests; ruff for lint/format; mypy (strict) for types
- Anthropic Python SDK for the Claude agent (milestone 3+)

## Architecture rules
- `engine/` is pure and deterministic: seed + config + ordered actions -> same game,
  every time. No I/O, no wall-clock time, no randomness except the seeded RNG,
  no LLM calls.
- Game state changes ONLY through validated actions in `engine/`. Chat never changes state.
- Every state change emits an event to the append-only log. Player views are built by
  filtering events on `visibility`. Agents never see `GameState` directly.
- All modes and variants are `GameConfig` flags, never forked code paths.
- Illegal actions return a structured rejection (`ok`, `code`, `message`,
  `legal_actions`). Never raise an exception for a player's mistake.

## Working style
- Build one milestone at a time (see the spec's Milestones). Plan first, then implement.
- Every rule gets a scenario test that sets up a specific state and checks the outcome.
  Engine-wide invariants get hypothesis property tests (card count is conserved,
  games terminate, replay reproduces the final state).
- Tests never call the Anthropic API. Use a fake client or recorded responses.
- Read `ANTHROPIC_API_KEY` from the environment. Never commit secrets or game logs
  containing them.

## Commands
- `uv run pytest`
- `uv run ruff check . && uv run ruff format .`
- `uv run mypy bohnanza`
