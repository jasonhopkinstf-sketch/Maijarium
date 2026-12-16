"""Prices and cost estimates (0.2.0).

Prices are US dollars per million tokens, from Anthropic's pricing table (Dec 2026).
Cache writes cost 1.25x input and cache reads 0.1x input. Haiku 5.5's price holds for
prompts up to 100K tokens; ours are about 13K. Maijel keeps a copy of the estimate in
supabase/functions/_shared/maijarium.ts so it can show a price before he taps Start;
change both together.
"""
from __future__ import annotations

from typing import Any

PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

# Models with server-side refusal fallback. Haiku 5.5 has none, so asking for it fails.
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

# A rough upper bound per run, from the Haiku test on Dec 16: each round is 7 actors plus
# the referee, 8 calls; each reads about 10K tokens of brief (cached after the first call
# per actor) plus about 3K of state, and writes about 1.5K (thinking included). 0.3.0: the
# round count is chosen per run, so the estimate takes it (8 rounds = the old 64 calls).
CALLS_PER_ROUND = 8
DEFAULT_ROUNDS = 8
CALLS_PER_RUN = CALLS_PER_ROUND * DEFAULT_ROUNDS
STATE_TOKENS = 3_000
BRIEF_TOKENS = 10_000
OUTPUT_TOKENS = 1_500


def cost_usd(model: str, usage: dict[str, int]) -> float | None:
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    return round((usage.get("input_tokens", 0) * pin
                  + usage.get("cache_creation_input_tokens", 0) * pin * 1.25
                  + usage.get("cache_read_input_tokens", 0) * pin * 0.1
                  + usage.get("output_tokens", 0) * pout) / 1e6, 4)


def estimate_usd(model: str, runs: int, rounds: int = DEFAULT_ROUNDS) -> float | None:
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    cached = (rounds - 1) / rounds  # each actor's brief is read from the cache on all but its first turn
    per_call_in = (STATE_TOKENS * pin
                   + BRIEF_TOKENS * (1 - cached) * pin * 1.25
                   + BRIEF_TOKENS * cached * pin * 0.1)
    per_call = (per_call_in + OUTPUT_TOKENS * pout) / 1e6
    return round(runs * CALLS_PER_ROUND * rounds * per_call, 2)


def total_cost(usage_by_model: dict[str, dict[str, int]]) -> float | None:
    total = 0.0
    for model, u in usage_by_model.items():
        c = cost_usd(model, u)
        if c is None:
            return None
        total += c
    return round(total, 4)


def add_usage(into: dict[str, int], u: Any) -> None:
    for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        into[k] = into.get(k, 0) + (getattr(u, k, 0) or 0)
