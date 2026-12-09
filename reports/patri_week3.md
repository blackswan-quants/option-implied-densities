# Implemented functions: Databento adapter and risk-free rate

Patrizio, week 3 (branch `databeto_adapter`)

This week connects the pipeline to real data. It adds two inputs that `run_pipeline` needs: the option chain of an event, taken from the Databento files, and the rate `r`, taken from FRED. Neither function is wired into `run_pipeline` yet. That part belongs to whoever owns the pipeline.

## Databento adapter (`src/oid/data/databento.py`, new)

`scripts/download_events.py` saves one Parquet file per event in `data/chains/{event_id}.parquet`. Each file holds the OPRA `cbbo-1m` bars of the observation window, one row per contract per minute, joined with the `definition` records. Only the event expiry is kept. The adapter turns one of these files into a chain in the pipeline's long format (`CHAIN_COLUMNS`: `strike, option_type, bid, ask, mid`).

- `load_event_chain(event_id, chains_dir, as_of=None)`: the entry point. It reads the event file and returns a `ChainSnapshot`. When `as_of` is None, the snapshot is the last bar of the window: 13:59 ET for FOMC and 15:55 ET for CPI and NFP, as set by the download.
- `ChainSnapshot`: a frozen dataclass with `chain`, `as_of` (UTC) and `expiry` (16:00 New York). Its fields are exactly the inputs that `time_to_expiry` and `run_pipeline` take.
- `read_raw_chain(path)`: reads the Parquet file and keeps only the columns the adapter needs. It raises `ValueError` if a column is missing or the file is empty.
- `snapshot_chain(raw, as_of=None)`: builds the chain at `as_of` using the same rule as `scripts/merge_chain.py`.
  - For each contract it takes the last bar at or before `as_of`, because from 2025 on some contracts skip minutes.
  - Bid and ask come from the same bar.
  - A missing bid becomes 0.0 and a missing ask stays NaN.
  - The chain is sorted by `option_type`, then `strike`.
  - It returns the time of the bar it used, and raises if `as_of` is naive or falls outside the window.
  - It drops no quotes. Filtering is the job of `clean_chain`.
- `expiry_from_raw(raw)`: reads the expiry date from Databento's `expiration` column. A value of exactly 00:00 UTC is a date-only convention, so the UTC date is used; any other time is first converted to New York. The function returns 16:00 New York on that date and raises if the file contains more than one expiry.

Example:

```python
from pathlib import Path
from oid.data.chain import clean_chain, time_to_expiry
from oid.data.databento import load_event_chain

snap = load_event_chain("FOMC_2024-07-31", Path("data/chains"))
chain = clean_chain(snap.chain)
T = time_to_expiry(snap.as_of, snap.expiry)
```

On the real files, T agrees with `data/events.csv`: 2.0 h for FOMC 2024-07-31 and 24.08 h for CPI 2022-06-10.

## Risk-free rate (`scripts/download_rates.py`, `src/oid/data/rates.py`, new)

The rate is the 1-month constant maturity Treasury yield, FRED series `DGS1MO`. It is quoted in percent, one value per business day. The pipeline needs `r` as an annual continuously compounded rate, so that `D = exp(-rT)`.

- `scripts/download_rates.py`: downloads the FRED CSV (no API key needed) starting from 2022-05-01 and writes two files to `data/rates/`. `DGS1MO_raw.csv` is the file exactly as downloaded, and `DGS1MO.csv` is the cleaned series with columns `date, rate`. Run it from the repo root with `uv run python scripts/download_rates.py [start_date]`.
- `clean_fred_series(raw, series_id="DGS1MO")`: cleans and converts the raw series.
  - Days without a value are dropped: weekends and bond market holidays, shown as `.` in older files and as an empty cell in newer ones.
  - Percent is converted to decimal, then to continuous compounding with `r = ln(1 + y)`.
  - The result is sorted by date.
  - It raises if the column is missing, if a date appears twice or if no value is left.
- `load_rates(path)`: reads `data/rates/DGS1MO.csv` and returns a `pd.Series` of `r` indexed by date.
- `rate_at(as_of, rates, max_stale_days=5)`: returns the rate to use for a snapshot.
  - It takes the last rate dated strictly before the New York calendar day of `as_of`. FRED publishes a day's yield only after the close, so using the same day would be look-ahead.
  - It skips weekends and holidays.
  - It raises if `as_of` is naive, if no earlier rate exists, or if the last rate is more than `max_stale_days` old. The default of 5 still covers a Tuesday after a Monday holiday.

Example:

```python
from oid.data.rates import load_rates, rate_at

rates = load_rates(Path("data/rates/DGS1MO.csv"))
r = rate_at(snap.as_of, rates)
```

On the real series, `rate_at` works for all 142 available events, with `r` between 0.77% and 5.45%.

## Dependencies

`pyarrow>=18.0` has been added to the project dependencies, because the package now reads Parquet. Run `uv sync` once after pulling.

## Tests

- `tests/test_databento.py` (11 tests) runs on a small synthetic Parquet file written to `tmp_path`, never on real data because of the OPRA licence. It covers the long format, the default and a chosen `as_of`, a contract that skips minutes, a missing bid, bid and ask from the same bar, the window and timezone errors, and the expiry rules.
- `tests/test_rates.py` (15 tests) runs on small fake FRED CSVs in both the old and the new format, with no network. It covers holidays being dropped, the percent-to-continuous conversion, the error cases, the previous-day rule (never the same day), the weekend and holiday skip, the New York date as opposed to the UTC date, and the stale-data error.

`ruff check`, `ruff format --check`, `mypy` (strict) and `pytest` all pass: 62 tests.

## Open points

- **Rates in git**: `data/*` is gitignored, so `data/rates/` is not committed. FRED data is public and could be committed by adding an exception to `.gitignore`. Otherwise each member runs the download script.
- **Debt-ceiling period**: in April and May 2023 the 1-month bill yield is distorted by the US debt-ceiling standoff (a dip to about 3.3%, then a peak of 5.85%). Events in that period may deserve a check of `r`, for example against the rate implied by put-call parity.
- **Wiring**: `load_event_chain` and `rate_at` still have to be called inside `run_pipeline`, or in the event loop of part B.
