# Provenance: NYSE calendar 2020-2026

Technical source manifest for `nyse_calendar.py`, checked 2026-11-19. This is input metadata for the research module; owner-facing reports belong in the Obsidian vault.

The fixed table records cash-equity core sessions, 09:30-16:00 America/New_York, or 09:30-13:00 on announced early-close dates. Pandas timezone conversion supplies DST. Both range endpoints are inclusive local session-date labels. Dates outside 2020-2026 fail explicitly. This is not a futures, options, bond, extended-hours or intraday-halt calendar.

## Official sources

- [NYSE core trading hours and 2026 holiday/early-close table](https://www.nyse.com/trade/hours-calendars): current core hours; 2026 holidays and the two early closes on November 27 and December 24. July 2, 2026 is a full session; July 3 is closed.
- [NYSE announcement, 2020-2022](https://s2.q4cdn.com/154085107/files/doc_news/archive/91a5230f-7233-4a93-b30a-79c9411ebdbe.pdf), published 2019-12-09: controlling table for 2020 and 2021. Early closes: 2020-11-27, 2020-12-24, 2021-11-26. The 2022 table in this older release predates the addition of Juneteenth and is superseded by the next source.
- [NYSE announcement, 2022-2024](https://ir.theice.com/press/news-details/2021/NYSE-Group-Announces-2022-2023-and-2024-Holiday-and-Early-Closings-Calendar/default.aspx), published 2021-12-27: 2022 holidays include June 20; 2022-11-25 early close. The New Year footnote expressly confirms no observed closure for Saturday 2022-01-01, so 2021-12-31 remains open.
- [NYSE announcement, 2023-2025](https://ir.theice.com/press/news-details/2022/NYSE-Group-Announces-2023-2024-and-2025-Holiday-and-Early-Closings-Calendar/default.aspx), published 2022-12-21: regular holiday and early-close tables for 2023-2025. July 3 is early close in all three years; Christmas Eve is early close in 2024 and 2025, but not in 2023 because it falls on Sunday.
- [NYSE exceptional closure for President Carter](https://ir.theice.com/press/news-details/2024/The-New-York-Stock-Exchange-Will-Close-Markets-on-January-9-to-Honor-the-Passing-of-Former-President-Jimmy-Carter-on-National-Day-of-Mourning/default.aspx), published 2024-12-30: 2025-01-09 is excluded in addition to the regular annual holiday table.

## Verification and boundaries

Command from the repository root:

```powershell
.\.venv\Scripts\python.exe noise_band_research\nyse_calendar.py --self-check
```

Checks cover annual session counts (253, 252, 251, 250, 252, 250, 251), all fourteen early-close dates, spring/autumn DST boundaries, Juneteenth's 2022 introduction, the New Year exception, Carter closure, empty holiday-only range, inclusive endpoints and rejected unsupported/reversed ranges. The table has 1,759 sessions in total. Intraday exchange-wide or instrument-specific halts are outside this calendar and need bar-quality handling in the caller. Any extension beyond 2026 requires updating the table from official notices and validating that year's exceptions.
