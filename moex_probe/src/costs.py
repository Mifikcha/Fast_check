"""Section 4: one side and round trip in bps of contract value, by instrument and broker scenario."""

from __future__ import annotations

from typing import Any

import pandas as pd

SCENARIOS = ("taker_taker", "maker_taker", "maker_maker")


def fee_group(group: str, perpetual: bool) -> str:
    """Tariff group: ISS GROUPTYPE, except perpetual futures on shares (own 0.03% rate)."""
    return "perp_stock" if perpetual and group == "Акции" else group


def broker_bps(scenario: dict[str, float], value_rub: float) -> float:
    return 1e4 * scenario["rub"] / value_rub if "rub" in scenario else 100.0 * scenario["pct"]


def side_bps(c: dict[str, Any], group: str, value_rub: float, broker: dict[str, float], *, taker: bool) -> float:
    fee = c["taker_fee_pct"][group] if taker else c["maker_fee_pct"]
    return 100.0 * fee + broker_bps(broker, value_rub)


def round_trips(c: dict[str, Any], group: str, value_rub: float, half_spread_bps: float, broker: dict[str, float]) -> dict[str, float]:
    """Fees + broker on both sides; half spread on every taker side (Stage 4 convention, maker side pays none)."""
    t = side_bps(c, group, value_rub, broker, taker=True) + half_spread_bps
    m = side_bps(c, group, value_rub, broker, taker=False)
    return {"taker_taker": 2 * t, "maker_taker": t + m, "maker_maker": 2 * m}


def cost_table(instruments: pd.DataFrame, c: dict[str, Any]) -> pd.DataFrame:
    """instruments: name, group, value_rub, half_spread_bps, exec_group. One row per instrument x broker scenario."""
    rows = []
    for inst in instruments.itertuples(index=False):
        for bname, b in c["broker_scenarios"].items():
            rt = round_trips(c, inst.group, inst.value_rub, inst.half_spread_bps, b)
            rows.append({"instrument": inst.name, "group": inst.group, "broker": bname, "value_rub": inst.value_rub,
                         "taker_fee_bps": 100.0 * c["taker_fee_pct"][inst.group], "broker_bps_side": broker_bps(b, inst.value_rub),
                         "half_spread_bps": inst.half_spread_bps,
                         "execution_fee_bps": 100.0 * c["execution_fee_pct"].get(inst.exec_group, float("nan")),
                         **rt})
    return pd.DataFrame(rows)
