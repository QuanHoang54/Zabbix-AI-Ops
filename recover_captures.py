#!/usr/bin/env python3
"""
Recover corrupt capture CSVs by re-fetching from Zabbix history.

Reads each run dir's `summary.json` (phase timeline + targets) and uses
the *correct* `fetch_latest_metrics` to rebuild clean per-host CSVs at
the original timestamps + labels. Original (corrupt) CSVs are renamed
to `*.corrupt.csv` for safety; the fixed CSV takes the canonical name.

Usage:
    python recover_captures.py                       # all runs in data/captured
    python recover_captures.py 20260425_124302 ...   # specific run dirs
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'Users' / 'tonydinh' / 'src'))

from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD,
)
from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS

CAPTURED_DIR = PROJECT_ROOT / 'data' / 'captured'


def label_for_ts(timeline: list[dict], ts: datetime) -> str | None:
    """Return the attack_label active at `ts`, or None if outside all phases."""
    for ph in timeline:
        start = datetime.fromisoformat(ph['start'])
        end   = datetime.fromisoformat(ph['end'])
        if start <= ts <= end:
            return ph['label']
    return None


def recover_run(run_dir: Path, zapi: ZabbixAPIClient) -> bool:
    summary_p = run_dir / 'summary.json'
    if not summary_p.exists():
        print(f'  [skip] {run_dir.name}: no summary.json')
        return False
    summary = json.loads(summary_p.read_text())
    timeline = summary['timeline']
    if not timeline:
        print(f'  [skip] {run_dir.name}: empty timeline')
        return False

    # Window covers the entire run (warmup start → cooldown end).
    overall_start = datetime.fromisoformat(timeline[0]['start'])
    overall_end   = datetime.fromisoformat(timeline[-1]['end'])
    # fetch_latest_metrics looks back from "now", so we must request enough
    # minutes to reach overall_start (plus 10 min slack on both ends).
    now = datetime.now()
    minutes = max(2, int((now - overall_start).total_seconds() / 60) + 10)

    hosts = summary.get('capture_hosts') or summary.get('hosts') or []
    print(f'\n=== {run_dir.name} ===')
    print(f'  window: {overall_start} → {overall_end}  (~{minutes} min)')
    print(f'  hosts: {hosts}')
    print(f'  phases: {[(p["label"], p["seconds"]) for p in timeline]}')

    for host in hosts:
        out_p     = run_dir / f'{host}_all.csv'
        backup_p  = run_dir / f'{host}_all.corrupt.csv'

        # Fetch covers from now back to overall_start (already includes slack).
        try:
            df = zapi.fetch_latest_metrics(host, ZABBIX_MONITOR_ITEM_KEYS,
                                           minutes=minutes)
        except Exception as e:
            print(f'  [{host}] fetch failed: {e}')
            continue

        # Filter to the run window
        df['ts'] = pd.to_datetime(df['ts'])
        mask = (df['ts'] >= overall_start) & (df['ts'] <= overall_end)
        df = df.loc[mask].sort_values('ts').reset_index(drop=True)
        if df.empty:
            print(f'  [{host}] no rows in window — Zabbix may have evicted history')
            continue

        # Apply attack_label per row from the timeline
        df['attack_label'] = df['ts'].apply(
            lambda t: label_for_ts(timeline, t.to_pydatetime()) or 'normal'
        )
        df['captured_at'] = datetime.now().isoformat(timespec='seconds')

        # Canonical column order: ts, sorted metrics, attack_label, captured_at
        metric_cols = sorted(c for c in df.columns
                             if c not in ('ts', 'attack_label', 'captured_at'))
        df = df[['ts'] + metric_cols + ['attack_label', 'captured_at']]

        # Backup the corrupt original (only once)
        if out_p.exists() and not backup_p.exists():
            out_p.rename(backup_p)
            print(f'  [{host}] backed up corrupt → {backup_p.name}')
        df.to_csv(out_p, index=False)
        labels = df['attack_label'].value_counts().to_dict()
        print(f'  [{host}] wrote {len(df)} rows → {out_p.name}  labels={labels}')

        # Re-slice per attack
        for attack in summary.get('attacks', []):
            sub = df[df['attack_label'] == attack]
            if sub.empty:
                continue
            slice_p = run_dir / f'{host}_{attack}.csv'
            slice_backup = run_dir / f'{host}_{attack}.corrupt.csv'
            if slice_p.exists() and not slice_backup.exists():
                slice_p.rename(slice_backup)
            sub.to_csv(slice_p, index=False)
            print(f'  [{host}] sliced {len(sub)} rows → {slice_p.name}')

    return True


def main() -> int:
    args = sys.argv[1:]
    if args:
        run_dirs = [CAPTURED_DIR / a for a in args]
    else:
        run_dirs = sorted(p for p in CAPTURED_DIR.iterdir()
                          if p.is_dir() and (p / 'summary.json').exists())

    print(f'Recovering {len(run_dirs)} run(s) from Zabbix history...')

    zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    zapi.login()
    try:
        ok = 0
        for d in run_dirs:
            if recover_run(d, zapi):
                ok += 1
        print(f'\nDone — recovered {ok}/{len(run_dirs)} runs')
    finally:
        zapi.logout()
    return 0


if __name__ == '__main__':
    sys.exit(main())
