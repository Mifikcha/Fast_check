"""NYSE cash-equity core sessions for 2020-2026; sources in calendar_sources.md."""

from __future__ import annotations

import argparse

import pandas as pd


# ponytail: verified 2020-2026 only; extend from official NYSE notices before new years.
HOLIDAYS = {
    2020: "01-01 01-20 02-17 04-10 05-25 07-03 09-07 11-26 12-25",
    2021: "01-01 01-18 02-15 04-02 05-31 07-05 09-06 11-25 12-24",
    2022: "01-17 02-21 04-15 05-30 06-20 07-04 09-05 11-24 12-26",
    2023: "01-02 01-16 02-20 04-07 05-29 06-19 07-04 09-04 11-23 12-25",
    2024: "01-01 01-15 02-19 03-29 05-27 06-19 07-04 09-02 11-28 12-25",
    2025: "01-01 01-09 01-20 02-17 04-18 05-26 06-19 07-04 09-01 11-27 12-25",
    2026: "01-01 01-19 02-16 04-03 05-25 06-19 07-03 09-07 11-26 12-25",
}
EARLY_CLOSES = {
    2020: "11-27 12-24",
    2021: "11-26",
    2022: "11-25",
    2023: "07-03 11-24",
    2024: "07-03 11-29 12-24",
    2025: "07-03 11-28 12-24",
    2026: "11-27 12-24",
}


def schedule(start, end) -> pd.DataFrame:
    """Return inclusive NYSE session dates and UTC core-session boundaries.

    start/end are calendar-date labels, not instant filters. An aware Timestamp's
    displayed date is used. The final minute candle starts one minute before close.
    Intraday halts, pre/post-market trading and auction execution are not modeled.
    """
    first, last = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if first > last or first.year < 2020 or last.year > 2026:
        raise ValueError("Require ordered calendar dates within 2020-01-01..2026-12-31")
    holidays = {f"{year}-{date}" for year, dates in HOLIDAYS.items() for date in dates.split()}
    early = {f"{year}-{date}" for year, dates in EARLY_CLOSES.items() for date in dates.split()}
    dates = pd.date_range(first, last, freq="B").strftime("%Y-%m-%d")
    dates = dates[~dates.isin(holidays)]
    opens = pd.to_datetime(dates + " 09:30").tz_localize("America/New_York").tz_convert("UTC")
    closes = pd.to_datetime([date + (" 13:00" if date in early else " 16:00") for date in dates])
    closes = closes.tz_localize("America/New_York").tz_convert("UTC")
    return pd.DataFrame({"market_open": opens, "market_close": closes},
                        index=pd.Index(dates, name="session"))


def self_check() -> None:
    all_days = schedule("2020-01-01", "2026-12-31")
    assert all_days.index.is_unique and all_days.index.is_monotonic_increasing
    assert str(all_days.market_open.dt.tz) == str(all_days.market_close.dt.tz) == "UTC"
    assert all_days.groupby(all_days.index.str[:4]).size().to_dict() == {
        "2020": 253, "2021": 252, "2022": 251, "2023": 250,
        "2024": 252, "2025": 250, "2026": 251,
    }
    assert all_days.loc["2021-12-31", "market_close"] == pd.Timestamp("2021-12-31 21:00Z")
    assert "2021-06-18" in all_days.index
    for date in ("2022-06-20", "2025-01-09", "2026-07-03", "2026-04-03"):
        assert date not in all_days.index, date
    assert all_days.loc["2026-07-02", "market_close"] == pd.Timestamp("2026-07-02 20:00Z")
    for date, utc_hour in (("2024-03-08", 14), ("2024-03-11", 13),
                           ("2024-11-01", 13), ("2024-11-04", 14)):
        assert all_days.loc[date, "market_open"] == pd.Timestamp(f"{date} {utc_hour}:30Z")
    duration = (all_days.market_close - all_days.market_open).dt.total_seconds() / 60
    assert set(duration) == {210, 390}
    expected_early = {f"{year}-{date}" for year, dates in EARLY_CLOSES.items() for date in dates.split()}
    assert set(duration[duration.eq(210)].index) == expected_early
    assert len(schedule("2026-07-03", "2026-07-05")) == 0
    assert len(schedule("2026-07-02", "2026-07-02")) == 1
    for first, last in (("2019-12-31", "2020-01-01"), ("2026-12-31", "2027-01-01"),
                        ("2026-01-02", "2026-01-01")):
        try:
            schedule(first, last)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid range must fail")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        print("NYSE calendar self-check passed: 1759 sessions, 14 early closes, 2020-2026")
    else:
        parser.print_help()
