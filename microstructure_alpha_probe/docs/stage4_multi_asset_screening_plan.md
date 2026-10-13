# Stage 4 plan — multi-asset economic-ceiling screening (frozen 2026-10-13)

Cheap, descriptive, model-free. Question: is the Stage 3 BTCUSDT result ("no horizon up to
1 h needs < 60 % direction accuracy at 11 bps taker round trip") specific to BTC, or do other
Bybit linear perpetuals have a clearly better ratio of move size to full cost, stably over
time? Output: a ranked table and 5–8 finalists chosen by a rule frozen in advance. Finalists
are candidates for full order-book recording (Stage 5), not strategies.

1. Freeze every parameter in `configs/stage4_screening.yaml` before any download: universe
   rule, 90-day period and halves split, horizons, fees (VIP0 taker 5.5 / maker 2.0 bps per
   side, confirmed by the user), cost scenarios, notionals, volatility regime, L1 sampling,
   quality limits, finalist rule, API limits, BTC calibration window. Every command writes
   the SHA-256 of the section/file to its manifest before work; the analysis manifest
   records the hash before computing. Nothing in Stage 1–3 is modified; Stage 3 functions
   (`required_accuracy`, `accuracy_class`, `phase_offsets`) are imported unchanged.
2. Public REST client (stdlib `urllib`): global rate limit (≤ 3.5 req/s for klines, the L1
   recorder adds ≈ 1.3 req/s, total < 5), exponential backoff with jitter on 429/5xx/network
   errors and on Bybit `retCode` rate-limit codes, every error/retry in `events.jsonl`.
3. `screen-universe`: paginate `instruments-info` by cursor, read `tickers`; keep USDT
   `LinearPerpetual` in `Trading`; drop `launchTime > start − (min_listing_days − 90) d`;
   take top-N by `turnover24h` plus `always_include`. Raw responses stored with request
   parameters and receive time under `data/screening/raw/universe/<snapshot>/`; the snapshot
   `universe.csv` is immutable. Survivorship bias is stated in the report.
4. `fetch-klines`: 1-minute klines in fixed 1000-minute windows aligned to the period start
   (plus the BTC calibration window). One immutable part per (symbol, window) with parsed
   rows, request parameters, receive time and the raw response; existing parts are skipped
   (resume) and never replaced; empty windows are stored too. Assembly: deduplicated,
   ascending, on the complete minute grid — missing minutes stay missing and are flagged.
   `kline_quality.csv`: missing %, zero-volume %, longest gap; violators keep their rows with
   `excluded_quality` and never become finalists.
5. `record-l1 --hours 48`: one WebSocket to `tickers.{symbol}` (subscribe in batches of 10,
   ping/heartbeat, stale detection, reconnect with backoff as in Stage 1, delta merge on top
   of snapshot). A 1 s sampler stores the last bid1/ask1/sizes and their age into immutable
   Parquet parts (rotation 15 min). In parallel, a round-robin REST loop fetches
   `orderbook limit=50` so each symbol is snapshotted every 60 s; raw responses are stored in
   Parquet parts. A status file records start/last flush; the analysis uses whatever has
   been published and reports the actual covered duration.
6. `screen-analyze`: per symbol, horizon h ∈ {5…240} min and causal volatility tercile
   (RV of 1-min log close returns over the previous 60 min, full window required; tercile
   edges per symbol over the period — descriptive, saved): `m = 1e4·log(close[t+h]/close[t])`
   on non-overlapping UTC phases (all phases for h ≤ 60, else ≤ 60 evenly spaced, as Stage 3),
   point valid only if all minutes in [t, t+h] exist; median and min/max over phases; cells
   with median n per phase < 100 are `insufficient`. Full round-trip cost for scenario S and
   notional N: `fee_S + k_S · (½·median_spread + impact_beyond_touch(N))`, where k_S is the
   number of taker sides (2/1/0). Half the spread per taker side matches Stage 3's `s`
   (half entry + half exit) because m is measured mid-to-mid in expectation; a full spread per
   side would double count. Impact is also reported against mid (= half spread + beyond
   touch), which is the quantity used for the `max_impact_bps_at_base_notional` filter.
   `p* = 0.5 + cost/(2·E|m|)` via Stage 3 `required_accuracy`. Maker sides add no spread or
   impact; fill probability and adverse selection are ignored, so maker scenarios are an
   optimistic bound. Halves (by entry time vs split): same metrics, Spearman of the rank
   metric across symbols, per-symbol rank shift.
7. Finalists, deterministic: (a) drop `excluded_quality`, missing L1, `insufficient_depth` at
   the base notional, median spread > 3 bps, median impact vs mid at base notional > 3 bps;
   (b) metric = min over h ∈ {30, 60, 120} of p* in the high-vol tercile, taker_taker, base
   notional, sufficient cells only; (c) require a finite metric in both halves and
   |rank_H1 − rank_H2| ≤ 15 (ranks among eligible symbols per half); (d) take the 6 best
   non-benchmark symbols by full-period metric (ties by symbol) and add BTCUSDT and ETHUSDT.
   If nobody reaches p* ≤ 60 % at taker_taker, the report says so and shows from which
   scenario candidates appear.
8. Sanity: BTC E|m| from klines over 2026-10-06…12 vs Stage 3 mid-based E|m| at 5/15/30/60 min
   (±10 %), BTC p* vs Stage 3 order of magnitude, impact monotone in notional, spread ≥ 1
   tick, Stage 1–3 file hashes equal before/after.
9. Artifacts in a new `runs/screening/<UTC>/`: tables, `finalists.json`,
   `sanity_checks.json`, `screening_manifest.json`, 5 PNGs, Russian `screening_report.md`;
   `report-screen --analysis` re-renders from tables. Tests on synthetic data and mocked API.
   Then smoke (3 symbols, 7 days, 15 min L1), the 48 h recording in parallel with the full
   kline download, the analysis (interim with explicit L1 duration if the recording is still
   running), and manual review.

Acceptance: Stage 1–3 unchanged (hashes); all parameters and the finalist rule fixed and
hashed before analysis; raw API responses stored and never overwritten; non-overlapping
samples; causal regimes; BTC calibration against Stage 3 performed; taker costs include
spread and impact; the report separates the description of the period from candidates for
future testing.
