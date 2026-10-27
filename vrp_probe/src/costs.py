"""Execution costs on Bybit: half-spread model, option fee with the 7% cap, delivery fee with the 12.5% cap."""

from __future__ import annotations

from typing import Any


def half_spread(abs_delta: float, cfg: dict[str, Any], mult: float = 1.0, measured: dict[float, float] | None = None) -> float:
    """Fraction of the option price. `measured` (bucket max_abs_delta -> hs) raises the prior, never lowers it."""
    for b in cfg["costs"]["half_spread_prior"]:
        if abs_delta < b["max_abs_delta"]:
            hs = b["hs"]
            if measured is not None and measured.get(b["max_abs_delta"]) is not None:
                hs = max(hs, measured[b["max_abs_delta"]])
            return hs * mult
    raise ValueError(abs_delta)


def fill(fair: float, hs: float, tick: float, side: int) -> float:
    """side +1 = we buy, -1 = we sell; the half-spread is at least one tick; a sale never pays to sell."""
    return max(fair + side * max(hs * fair, tick), 0.0) if hs > 0 else fair


def option_fee(price: float, index: float, rate: float, cap: float) -> float:
    """Per unit of underlying."""
    return min(rate * index, cap * price)


def delivery_fee(intrinsic: float, settle: float, rate: float, cap: float) -> float:
    """Per unit; charged on every leg that finishes in the money (buyer and seller both pay)."""
    return min(rate * settle, cap * intrinsic) if intrinsic > 0 else 0.0
