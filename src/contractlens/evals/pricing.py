"""List prices per million tokens (input, output) for the models the harness is likely to see,
so a report can say what a run cost and what 1,000 questions would cost. Prices are the
published pay-as-you-go list prices at the time of writing; override with
CONTRACTLENS_PRICE_IN_PER_1M / CONTRACTLENS_PRICE_OUT_PER_1M for anything else."""

from __future__ import annotations

import os

LIST_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    # Google
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    # OpenAI
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    # Anthropic
    "claude-haiku-5-5": (1.00, 5.00),
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-opus-5-5": (15.00, 75.00),
    # Others
    "deepseek-chat": (0.27, 1.10),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def price_per_1m(model: str | None) -> tuple[float, float] | None:
    env_in, env_out = os.getenv("CONTRACTLENS_PRICE_IN_PER_1M"), os.getenv("CONTRACTLENS_PRICE_OUT_PER_1M")
    if env_in and env_out:
        return float(env_in), float(env_out)
    if not model:
        return None
    name = model.split("/")[-1]  # openrouter-style "vendor/model"
    for key, prices in LIST_PRICES_PER_1M.items():
        if name == key or name.startswith(key + "-"):
            return prices
    return None


def cost_usd(model: str | None, input_tokens: int, output_tokens: int) -> float | None:
    prices = price_per_1m(model)
    if prices is None:
        return None
    return (input_tokens * prices[0] + output_tokens * prices[1]) / 1_000_000
