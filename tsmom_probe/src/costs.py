"""Execution costs from the Stage 4 snapshot: taker fee + median half-spread + impact beyond the touch at notional N."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .common import REPO


class CostModel:
    def __init__(self, cfg: dict[str, Any]) -> None:
        c = cfg["costs"]
        self.fee_bp, self.maker_bp = c["taker_bp"], c["maker_bp"]
        self.n = np.array([0.0] + list(c["impact_notionals"]))
        sd = pd.read_csv(REPO / cfg["data"]["stage4_spread_depth"])
        turn = pd.read_csv(REPO / cfg["data"]["stage4_universe"]).set_index("symbol")["turnover24h"]
        imp = np.c_[np.zeros(len(sd)), sd[[f"{c['impact_col']}_{n}" for n in c["impact_notionals"]]].to_numpy(float)]
        # book too thin for 50k (NaN in Stage 4): extend the 1k-10k slope
        for j in range(2, imp.shape[1]):
            slope = (imp[:, j - 1] - imp[:, j - 2]) / (self.n[j - 1] - self.n[j - 2])
            imp[:, j] = np.where(np.isnan(imp[:, j]), imp[:, j - 1] + slope * (self.n[j] - self.n[j - 1]), imp[:, j])
        # monotone in N: a larger order never costs less per unit than a smaller one
        imp = np.maximum.accumulate(imp, axis=1)
        self.table = pd.DataFrame(np.c_[sd["median_spread_bps"].to_numpy() / 2, imp], index=sd["symbol"],
                                  columns=["hs"] + [f"i{int(x)}" for x in self.n])
        self.table["turnover"] = turn.reindex(self.table.index).to_numpy()
        # decile fallback for symbols without a Stage 4 row
        q = pd.qcut(self.table["turnover"], 10, labels=False, duplicates="drop")
        self.edges = self.table["turnover"].groupby(q).min().sort_index().to_numpy()
        self.decile = self.table.drop(columns="turnover").groupby(q).median()

    def row(self, sym: str, turnover_30d: float) -> tuple[np.ndarray, bool]:
        """(hs, i0, i1000, i10000, i50000) in bp and whether it is the decile fallback."""
        if sym in self.table.index:
            return self.table.loc[sym].drop("turnover").to_numpy(float), False
        d = int(np.clip(np.searchsorted(self.edges, np.nan_to_num(turnover_30d), side="right") - 1, 0, len(self.decile) - 1))
        return self.decile.iloc[d].to_numpy(float), True

    def impact_bp(self, r: np.ndarray, notional: float) -> tuple[float, bool]:
        """Piecewise linear through (0,0), 1k, 10k, 50k; beyond 50k the 10k-50k slope (flagged)."""
        i = r[1:]
        if notional <= self.n[-1]:
            return float(np.interp(notional, self.n, i)), False
        slope = max((i[-1] - i[-2]) / (self.n[-1] - self.n[-2]), 0.0)
        return float(i[-1] + slope * (notional - self.n[-1])), True

    def trade(self, sym: str, dw: float, capital: float, turnover_30d: float, mult: float = 1.0,
              maker: bool = False) -> dict[str, float]:
        """Cost of changing the weight by dw, as fractions of capital, split into fee / spread / impact."""
        a = abs(dw)
        if a == 0:
            return {"fee": 0.0, "spread": 0.0, "impact": 0.0, "extrap": 0, "fallback": 0, "impact_bp": 0.0}
        r, fb = self.row(sym, turnover_30d)
        if maker:
            return {"fee": a * self.maker_bp * 1e-4 * mult, "spread": 0.0, "impact": 0.0, "extrap": 0, "fallback": int(fb), "impact_bp": 0.0}
        ib, ex = self.impact_bp(r, a * capital)
        return {"fee": a * self.fee_bp * 1e-4 * mult, "spread": a * r[0] * 1e-4 * mult, "impact": a * ib * 1e-4 * mult,
                "extrap": int(ex), "fallback": int(fb), "impact_bp": ib}
