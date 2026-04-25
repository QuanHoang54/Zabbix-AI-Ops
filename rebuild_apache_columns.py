#!/usr/bin/env python3
"""
Rebuild the four ``apache.*`` columns in a captured Zabbix CSV by re-pulling
their values directly from Zabbix ``history.get``.

Why this exists
---------------
On 2026-04-25 the SQL-injection capture session
(``data/captured/Ubuntu-quannh4_3attacks_merged.csv``) was written with
``apache.sqli.count`` / ``apache.4xx.count`` / ``apache.5xx.count`` stuck at
``0.0`` for every row — including the 154 ``attack_label=sqli`` rows — because
the active-agent ``log.count[]`` items on ``Ubuntu-quannh4`` were not yet
producing data when the orchestrator polled them.  Only ``apache.req.rate``
returned non-zero values (and only because that key is the simple line counter).

This script:

1. Loads the target CSV (default = the merged 3-attack file).
2. For each unique host (``Ubuntu-quannh4`` for that file) it queries
   Zabbix ``history.get`` for the four ``apache.*`` item keys across the
   CSV's full timestamp window.
3. Reindexes the fetched series onto the CSV's per-second timestamps with
   forward-fill (the items publish every 60 s, so each second inherits the
   most recent published value).
4. Overwrites the four columns in-place.  A ``.bak`` copy of the original
   CSV is created on first run.

Usage
-----
    python rebuild_apache_columns.py                           # default merged file
    python rebuild_apache_columns.py path/to/file.csv          # explicit CSV
    python rebuild_apache_columns.py --host Ubuntu-quannh4 ... # override host
    python rebuild_apache_columns.py --dry-run                 # preview only
    python rebuild_apache_columns.py --no-backup               # skip .bak
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'Users' / 'tonydinh' / 'src'))

from src.middleware.config import (  # noqa: E402
    ZABBIX_API_PASSWORD,
    ZABBIX_API_USER,
    ZABBIX_SERVER_URL,
)
from utils.zabbix_api import ZABBIX_MONITOR_ITEM_KEYS, ZabbixAPIClient  # noqa: E402

DEFAULT_CSV = PROJECT_ROOT / 'data' / 'captured' / 'Ubuntu-quannh4_3attacks_merged.csv'

APACHE_ITEM_KEYS = [
    'apache.sqli.count',
    'apache.5xx.count',
    'apache.4xx.count',
    'apache.req.rate',
]


def _local_tz():
    return datetime.now().astimezone().tzinfo


def _utc_epoch_to_local_naive(epoch_series: pd.Series) -> pd.Series:
    return (pd.to_datetime(epoch_series.astype(int), unit='s', utc=True)
              .dt.tz_convert(_local_tz())
              .dt.tz_localize(None))


def _detect_host(csv_path: Path, override: str | None) -> str:
    if override:
        return override
    # Filenames look like ``<host>_<suffix>.csv`` (e.g. ``Ubuntu-quannh4_3attacks_merged.csv``
    # or ``Ubuntu-quannh4_all.csv``). Take everything before the first ``_``.
    return csv_path.stem.split('_', 1)[0]


def _fetch_apache_series(zapi: ZabbixAPIClient, hostname: str,
                         time_from: int, time_till: int) -> dict[str, pd.Series]:
    """Return ``{item_key: Series indexed by datetime}`` for the four apache keys."""
    host_id = zapi.get_host_id(hostname)
    items = zapi.get_items(host_id, search_keys=APACHE_ITEM_KEYS)

    missing = [k for k in APACHE_ITEM_KEYS if k not in items]
    if missing:
        print(f"  [warn] items not found on '{hostname}': {missing}")

    out: dict[str, pd.Series] = {}
    for key, item in items.items():
        records = zapi.fetch_history(
            item_ids=[item['itemid']],
            value_type=int(item['value_type']),
            time_from=time_from,
            time_till=time_till,
            limit=1_000_000,
        )
        if not records:
            print(f"  [warn] no history for '{key}' in window")
            out[key] = pd.Series(dtype=float)
            continue
        df = pd.DataFrame(records)
        # ``clock`` is a Unix epoch in UTC; convert to naive *local* time so
        # it lines up with the CSV's naive-local ``ts`` column.
        df['ts'] = _utc_epoch_to_local_naive(df['clock'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        s = (df.sort_values('ts')
               .drop_duplicates('ts', keep='last')
               .set_index('ts')['value'])
        out[key] = s
        print(f"  [ok]   {key:24s}  records={len(s):>5d}  "
              f"min={s.min():.2f}  max={s.max():.2f}  sum={s.sum():.2f}")
    return out


def rebuild_csv(csv_path: Path, host_override: str | None,
                make_backup: bool, dry_run: bool) -> int:
    if not csv_path.exists():
        print(f'[err] file not found: {csv_path}')
        return 2

    hostname = _detect_host(csv_path, host_override)
    print(f"\n=== {csv_path.name} ===")
    print(f"  host: {hostname}")

    df = pd.read_csv(csv_path, parse_dates=['ts'])
    if df.empty:
        print('  [skip] empty CSV')
        return 0

    # Pad the fetch window by 2 minutes so a 60s-period item that published
    # just before the first/after the last CSV row is still included.
    # NOTE: the CSV's ``ts`` column is naive *local* time (that's how
    # capture_attack_data.py writes it), but ``pd.Timestamp.timestamp()``
    # treats a naive Timestamp as UTC.  Use ``datetime.timestamp()`` via
    # ``to_pydatetime()`` so naive datetimes are correctly interpreted as
    # local time when converting to the Unix epoch Zabbix expects.
    pad = pd.Timedelta(minutes=2)
    t_from = int((df['ts'].min() - pad).to_pydatetime().timestamp())
    t_till = int((df['ts'].max() + pad).to_pydatetime().timestamp())
    print(f"  window: {df['ts'].min()}  ->  {df['ts'].max()}  "
          f"({len(df)} rows)")

    # Show the current state of the columns we're about to rewrite.
    print('  current values:')
    for k in APACHE_ITEM_KEYS:
        if k in df.columns:
            col = df[k]
            print(f'    {k:24s}  min={col.min():.2f}  max={col.max():.2f}  '
                  f'mean={col.mean():.2f}  nonzero={int((col != 0).sum())}')
        else:
            print(f'    {k:24s}  (column missing in CSV — will be added)')

    zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    zapi.login()
    try:
        series_by_key = _fetch_apache_series(zapi, hostname, t_from, t_till)
    finally:
        zapi.logout()

    # Re-index each series onto the CSV's timestamps using merge_asof
    # (forward-fill: each row inherits the most recent published value
    # from the 60s log.count items).
    csv_ts = df[['ts']].sort_values('ts').reset_index().rename(
        columns={'index': '_orig_idx'})

    new_cols: dict[str, pd.Series] = {}
    for key, series in series_by_key.items():
        if series.empty:
            new_cols[key] = pd.Series(0.0, index=df.index)
            continue
        s_df = series.rename('value').reset_index().rename(columns={'index': 'ts'})
        merged = pd.merge_asof(csv_ts, s_df, on='ts', direction='backward')
        merged = merged.set_index('_orig_idx').sort_index()
        # Anything before the first published value -> 0 (rather than NaN)
        new_cols[key] = merged['value'].fillna(0.0)

    # Diff summary
    print('  proposed values:')
    for k in APACHE_ITEM_KEYS:
        col = new_cols[k]
        print(f'    {k:24s}  min={col.min():.2f}  max={col.max():.2f}  '
              f'mean={col.mean():.2f}  nonzero={int((col != 0).sum())}')

    if dry_run:
        print('  [dry-run] no file written.')
        return 0

    if make_backup:
        bak = csv_path.with_suffix(csv_path.suffix + '.bak')
        if not bak.exists():
            shutil.copy2(csv_path, bak)
            print(f'  backup: {bak.name}')
        else:
            print(f'  backup already exists: {bak.name} (left untouched)')

    for k in APACHE_ITEM_KEYS:
        df[k] = new_cols[k].values

    df.to_csv(csv_path, index=False)
    print(f'  wrote: {csv_path}')
    return 0


# ══════════════════════════════════════════════════════════════════════
# Re-splice SQLi rows from the real Zabbix attack window
# ══════════════════════════════════════════════════════════════════════

def _fetch_full_metrics_window(zapi: ZabbixAPIClient, hostname: str,
                               t_from: int, t_till: int) -> pd.DataFrame:
    """Pull every ``ZABBIX_MONITOR_ITEM_KEYS`` value in [t_from, t_till].

    Returns a DataFrame with one column per item key plus a ``ts`` column
    (naive local time).  Mirrors the schema produced by
    ``ZabbixAPIClient.fetch_latest_metrics`` but lets us specify an explicit
    historical window instead of "last N minutes from now".
    """
    host_id = zapi.get_host_id(hostname)
    items = zapi.get_items(host_id, search_keys=ZABBIX_MONITOR_ITEM_KEYS)
    if not items:
        raise RuntimeError(f"No items found for host {hostname!r}")

    # Group by value_type for batched history.get
    by_vt: dict[int, list[str]] = {}
    id_to_key: dict[str, str] = {}
    for key, it in items.items():
        vt = int(it['value_type'])
        by_vt.setdefault(vt, []).append(it['itemid'])
        id_to_key[it['itemid']] = key

    rows: dict[int, dict] = {}
    for vt, ids in by_vt.items():
        recs = zapi.fetch_history(item_ids=ids, value_type=vt,
                                  time_from=t_from, time_till=t_till,
                                  limit=1_000_000)
        for r in recs:
            ts = int(r['clock'])
            key = id_to_key.get(r['itemid'])
            if key is None:
                continue
            rows.setdefault(ts, {'_clock': ts})[key] = float(r['value'])

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(list(rows.values())).sort_values('_clock').reset_index(drop=True)
    df['ts'] = _utc_epoch_to_local_naive(df['_clock'])
    df = df.drop(columns=['_clock'])

    # Ensure every expected key exists; fill missing then ffill/bfill
    for k in ZABBIX_MONITOR_ITEM_KEYS:
        if k not in df.columns:
            df[k] = np.nan
    df[ZABBIX_MONITOR_ITEM_KEYS] = df[ZABBIX_MONITOR_ITEM_KEYS].ffill().bfill()
    return df


def _detect_sqli_window(zapi: ZabbixAPIClient, hostname: str,
                        search_from: datetime, search_till: datetime,
                        pad_seconds: int = 90) -> tuple[datetime, datetime] | None:
    """Find the first contiguous nonzero ``apache.sqli.count`` block."""
    host_id = zapi.get_host_id(hostname)
    items = zapi.get_items(host_id, search_keys=['apache.sqli.count'])
    if not items:
        return None
    it = next(iter(items.values()))
    recs = zapi.fetch_history(item_ids=[it['itemid']], value_type=int(it['value_type']),
                              time_from=int(search_from.timestamp()),
                              time_till=int(search_till.timestamp()),
                              limit=100_000)
    nz = [int(r['clock']) for r in recs if float(r['value']) > 0]
    if not nz:
        return None
    nz.sort()
    # Group: gap > 180s breaks a block.
    blocks: list[list[int]] = [[nz[0]]]
    for ts in nz[1:]:
        if ts - blocks[-1][-1] <= 180:
            blocks[-1].append(ts)
        else:
            blocks.append([ts])
    biggest = max(blocks, key=len)
    start = datetime.fromtimestamp(biggest[0]) - timedelta(seconds=pad_seconds)
    end   = datetime.fromtimestamp(biggest[-1]) + timedelta(seconds=pad_seconds)
    return start, end


def resplice_sqli(csv_path: Path, host_override: str | None,
                  search_from: datetime, search_till: datetime,
                  cadence_seconds: int, make_backup: bool,
                  dry_run: bool) -> int:
    if not csv_path.exists():
        print(f'[err] file not found: {csv_path}')
        return 2
    hostname = _detect_host(csv_path, host_override)
    print(f"\n=== RESPLICE SQLi: {csv_path.name} ===")
    print(f"  host: {hostname}")
    print(f"  scanning Zabbix for SQLi between {search_from} and {search_till}")

    df = pd.read_csv(csv_path, parse_dates=['ts'])
    if 'attack_label' not in df.columns:
        print('  [err] CSV has no attack_label column')
        return 2
    n_old_sqli = int((df['attack_label'] == 'sqli').sum())
    print(f"  existing sqli rows in CSV: {n_old_sqli}")

    zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    zapi.login()
    try:
        win = _detect_sqli_window(zapi, hostname, search_from, search_till)
        if win is None:
            print('  [err] no SQLi activity found in scan window')
            return 1
        win_start, win_end = win
        print(f"  detected SQLi attack window: {win_start} -> {win_end}")

        full = _fetch_full_metrics_window(
            zapi, hostname,
            int(win_start.timestamp()), int(win_end.timestamp()),
        )
    finally:
        zapi.logout()

    if full.empty:
        print('  [err] Zabbix returned no metrics for that window')
        return 1

    # Resample to a uniform cadence (matches the existing CSV's per-second feel).
    full = full.set_index('ts').sort_index()
    grid_index = pd.date_range(start=full.index[0].floor('s'),
                               end=full.index[-1].ceil('s'),
                               freq=f'{cadence_seconds}s')
    full_grid = full.reindex(full.index.union(grid_index)).sort_index().ffill().bfill()
    full_grid = full_grid.loc[grid_index].reset_index().rename(columns={'index': 'ts'})

    # Build new sqli rows in the *exact* schema of the existing CSV.
    captured_at = datetime.now().isoformat(timespec='seconds')
    new_sqli = pd.DataFrame({'ts': full_grid['ts']})
    for col in df.columns:
        if col == 'ts':
            continue
        if col == 'attack_label':
            new_sqli[col] = 'sqli'
        elif col == 'captured_at':
            new_sqli[col] = captured_at
        elif col in full_grid.columns:
            new_sqli[col] = full_grid[col].values
        else:
            # Column not produced by Zabbix item.get (shouldn't happen) — fill 0.
            new_sqli[col] = 0.0
            print(f"  [warn] no Zabbix data for column '{col}' — filled with 0")

    print(f"  built {len(new_sqli)} replacement sqli rows  "
          f"(sqli_max={new_sqli['apache.sqli.count'].max():.0f}, "
          f"sqli_sum={new_sqli['apache.sqli.count'].sum():.0f}, "
          f"4xx_max={new_sqli['apache.4xx.count'].max():.0f})")

    # Splice: drop old sqli rows, append new, sort by ts.
    kept = df[df['attack_label'] != 'sqli'].copy()
    out = pd.concat([kept, new_sqli], ignore_index=True)
    out = out.sort_values('ts').reset_index(drop=True)
    out = out[df.columns.tolist()]  # preserve original column order

    print(f"  result: {len(out)} rows ({n_old_sqli} sqli removed, {len(new_sqli)} sqli added)")
    print(f"  label counts:\n{out['attack_label'].value_counts().to_string()}")

    if dry_run:
        print('  [dry-run] no file written.')
        return 0

    if make_backup:
        bak = csv_path.with_suffix(csv_path.suffix + '.presplice.bak')
        if not bak.exists():
            shutil.copy2(csv_path, bak)
            print(f'  backup: {bak.name}')

    out.to_csv(csv_path, index=False)
    print(f'  wrote: {csv_path}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='*', type=Path, default=[DEFAULT_CSV],
                    help=f'CSV file(s) to rewrite (default: {DEFAULT_CSV.relative_to(PROJECT_ROOT)})')
    ap.add_argument('--host', default=None,
                    help='Zabbix hostname (default: inferred from filename prefix)')
    ap.add_argument('--no-backup', action='store_true',
                    help='Do not create a .bak copy before overwriting')
    ap.add_argument('--dry-run', action='store_true',
                    help='Print what would change without writing')
    ap.add_argument('--resplice-sqli', action='store_true',
                    help='Also drop existing sqli-labeled rows and splice in '
                         'the actual SQLi attack window from Zabbix history.')
    ap.add_argument('--sqli-search-from', default='2026-04-25 11:00:00',
                    help='Earliest local time to scan for the SQLi attack '
                         '(default: 2026-04-25 11:00:00)')
    ap.add_argument('--sqli-search-till', default='2026-04-25 12:00:00',
                    help='Latest local time to scan for the SQLi attack '
                         '(default: 2026-04-25 12:00:00)')
    ap.add_argument('--sqli-cadence', type=int, default=1,
                    help='Seconds between rows in the spliced SQLi block '
                         '(default: 1)')
    args = ap.parse_args()

    rc = 0
    for csv in args.csv:
        if args.resplice_sqli:
            rc |= resplice_sqli(
                csv, args.host,
                search_from=datetime.fromisoformat(args.sqli_search_from),
                search_till=datetime.fromisoformat(args.sqli_search_till),
                cadence_seconds=args.sqli_cadence,
                make_backup=not args.no_backup,
                dry_run=args.dry_run,
            )
        rc |= rebuild_csv(csv, args.host,
                          make_backup=not args.no_backup,
                          dry_run=args.dry_run)
    return rc


if __name__ == '__main__':
    sys.exit(main())
