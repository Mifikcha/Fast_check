# Stage 3 plan — economic move ceiling (frozen 2026-10-13)

Descriptive, model-free. Question: at which horizon and in which causal regime is the
mid move large enough that even a good direction forecast pays taker entry + exit?
Output is a map "horizon × regime → required accuracy", used later to pre-register a
new independent experiment. It selects no strategy and confirms no signal.

1. Freeze parameters before any computation in a new file `configs/stage3_ceiling.yaml`
   (section `stage3_ceiling`): horizons 30…3600 s, fee assumption (taker 5.5 / maker 2.0
   bps per side — an assumption to verify against the real account), cost scenarios
   0…20 bps over the crossed bid/ask, base scenario 11 bps, move quantiles, regime
   definitions (past RV 60 s / 900 s terciles, UTC hour, |OBI 5| tails), accuracy bands
   55 % / 60 %, ±60 s exclusion buffers, phase cap (60), minimum cell n (100),
   candidate rule (p* ≤ 60 % at base cost on ≥ 5 of 7 days). SHA-256 of the section and
   of the file go to the manifest. Nothing existing (`pilot.yaml`,
   `confirmatory_ridge30.yaml`, old runs, raw parts, Stage 1/2 code) is modified.
2. Continuous week grid. Load each complete UTC day with Stage 2 `_day_frame` (same
   session concatenation, `source_missing`/`source_overlap` flags), plus up to one day
   of context before (for causal look-backs) and after (so the last hour of the last
   day can reach `t+3600` if data exist). Concatenate and reindex to one gapless 1 s
   grid; missing seconds are `source_missing`. Defects use the exact Stage 2 semantics
   (`missing | overlap | !book_valid | resync | stale`), then `buffered_eligibility`
   with ±60 s on every horizon, and `targets.add_targets` (exact self-join, full-path
   validity) for future mid/bid/ask. An observation belongs to the day of its entry
   time; context days only supply history/future and are never reported.
3. Causal regime variables at entry `t`: `realized_vol_60s` from the processed table and
   RV over 900 s recomputed on the continuous grid from 1 s log-mid returns in
   `(t−900, t]` (full window required); `obi_5` at `t`; UTC hour of `t`. Future values
   are only outcomes. Regime quantile edges are fitted once on all eligible entry
   seconds of the analysed week — explicitly descriptive, stored in
   `regime_edges.json` for later frozen reuse.
4. Per horizon `h`: non-overlapping samples on the absolute UTC phase grid
   (`epoch_s mod h = phase`); all phases for `h ≤ 60`, otherwise ≤ 60 evenly spaced
   phases. Per point: `move_mid_bps`, `|move|`, entry/exit spreads, oracle taker gross
   `max(log(bid₁/ask₀), log(bid₀/ask₁))`, wrong-direction taker gain, net per cost C.
   Per (scope = week | day, h, regime cell, phase): n, |move| quantiles/mean/std,
   oracle mean/quantiles, share `oracle_net > 0` per C, analytic
   `p* = 0.5 + (E[s] + C)/(2·E|m|)` with `s` = half entry + half exit spread, empirical
   `p = (C − E[wrong])/(E[right] − E[wrong])`, class (≤ 55 % realistic, ≤ 60 % hard,
   ≤ 100 % practically unreachable, > 100 % unreachable). Reported values are the median
   and min/max across phases (phases are not independent), never a pooled overlapping
   sample. Cells with median per-phase n < 100 are `insufficient`; each cell lists n
   and number of days.
5. Sanity checks to `sanity_checks.json`: mean |move| vs Stage 2
   `absolute_expected_move_bps` (warn > 20 %), excluded time per day vs Stage 2
   `data_quality_by_day.csv` (plus the larger per-horizon exclusion shown separately),
   `oracle_gross ≥ −(spread_entry + spread_exit)` for every point.
6. CLI `ceiling --experiment-id` (optional `--include-partial`, `--day` for smoke
   subsets — both labelled SMOKE) writes a new immutable
   `runs/long_<ID>/ceiling/<UTC timestamp>/` with the tables, `regime_edges.json`,
   `excluded_intervals.csv`, `sanity_checks.json`, `ceiling_manifest.json`, 6 PNGs and
   a Russian `ceiling_report.md`; `report-ceiling --analysis` re-renders plots and
   report from saved tables only.
7. Tests (`tests/test_stage3_ceiling.py`, synthetic): phases/non-overlap, oracle formula
   and sign, p* hand example incl. `unreachable`, midnight crossing (target from next day;
   next-day gap excludes), no look-ahead in regime variables, ±60 s buffers over
   `[t, t+h]`, hashes of `confirmatory_ridge30.yaml` and old runs unchanged by a run.
   Then full `pytest -q`, a one-day smoke, the full 7-day run, manual review of report,
   plots and sanity checks.

Acceptance: no existing file changes meaning; all parameters fixed before the run and
hashed; samples are non-overlapping; regime variables are causal; horizons up to 3600 s
cross midnight correctly; the report separates "description of this week" from
"candidates for future independent testing"; partial days and small cells are flagged,
never presented as evidence.
