# Real data: event calendar and SPXW option chains

Patrizio (branch `real-data`)

This branch adds the real option data for the study: the calendar of events, the scripts that download the SPXW chains from Databento, a quality check, and a script that turns each chain into the wide format used by `clean_chain`.

## Event calendar

`data/events.csv` lists 145 events from June 2022 to December 2026: 37 FOMC, 54 CPI and 54 NFP, on their actual release dates (shutdown delays in 2025 and 2026 included, see the `notes` column). For each event it gives:

- the observation window in New York time: FOMC on the same day 13:50-14:00, CPI and NFP on the previous trading day 15:45-15:55 (12:45-12:55 on half days), with UTC timestamps too
- the expiry: the first SPXW expiry that settles after the release, with settlement at 16:00 ET (or the early close)
- T from the end of the window to settlement, in calendar days / 365
- `overlap_flag`: only CPI 12 Jun 2024 overlaps another event (FOMC the same day), and it is left out of the main sample
- `data_status`: 142 events are available, the last 3 (December 2026) can be downloaded after the release

## Download

`scripts/download_events.py` downloads two Databento OPRA schemas for each event: `cbbo-1m` (consolidated bid/ask per minute, only inside the window) and `definition` (strike, expiry and call/put of each contract). It keeps only the contracts of the event expiry and saves one Parquet file per event in `data/chains/{event_id}.parquet`. For CPI and NFP the 15:55 bar is included (11 bars). For FOMC the 14:00 bar is left out (10 bars), because that is the announcement minute. `--cost` prints the cost without downloading anything. All 142 available events have been downloaded.

## Quality check

`scripts/check_data.py` builds a summary table of every event (contracts, strikes, minutes, missing bars, quotes without a bid, crossed quotes, two-sided strikes at the last minute) and flags anything suspicious. Given an event id, it also plots mid prices and spreads at the last bar. On the 142 events there are no crossed quotes and no missing asks. The only flags are missing bars from 2025 on (some contracts skip minutes when they don't change) and a different number of calls and puts on some days. Neither is a problem for the pipeline.

## Merged data

`scripts/merge_chain.py` turns a raw chain into one row per strike with `strike, call_bid, call_ask, put_bid, put_ask`. For each contract it takes the last quote at or before the snapshot minute (by default the last minute of the window), which handles the missing bars. A missing bid is stored as 0. Note that `interface.py` expects the long format (`strike, option_type, bid, ask, mid`), so one of the two will need a small conversion.

## Where the data is

The data is not in the repo, because the OPRA data is licensed (`.gitignore` ignores everything in `data/` except `events.csv`). The downloaded chains and the merged files are on Google Drive:

https://drive.google.com/drive/folders/1VAvtmrqDIlhta0VHS_vuUV7UCvWr_vNK?usp=sharing

To use them, put the two folders in `data/chains/` and `data/merged/`.

## Running the scripts

From the repo root. databento, pyarrow and matplotlib are not project dependencies, so `--with` adds them only for that run:

```bash
uv run --with pyarrow python scripts/merge_chain.py                  # all events
uv run --with pyarrow python scripts/merge_chain.py FOMC_2024-07-31  # one event
uv run --with matplotlib --with pyarrow python scripts/check_data.py
export DATABENTO_API_KEY="db-..."                                    # only to download again
uv run --with databento --with pyarrow python scripts/download_events.py --cost
```

The scripts were first in `src/oid/real data/`, which failed the CI lint (the folder name has a space, and the package rules don't allow `print`). They are now in `scripts/`, where `print` is allowed, and the rules for `src/` are unchanged.
