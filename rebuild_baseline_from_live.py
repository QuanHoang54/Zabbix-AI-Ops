"""
Rebuild system_specs.json baseline from CURRENT host workload.

Pulls live Zabbix metrics, filters out known attack windows, and updates
the `baseline` section of system_specs.json with current mean/std for all
21 features. Required before retraining whenever the host's normal
workload has drifted (busier desktop, heavier network, etc.).

Usage:
    # 4-hour pull from default host:
    python rebuild_baseline_from_live.py --minutes 240

    # Specific host:
    python rebuild_baseline_from_live.py --host Ubuntu-quannh --minutes 360

    # Exclude specific timestamps (HH:MM ranges, today only):
    python rebuild_baseline_from_live.py --exclude 03:10-03:30
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'Users' / 'tonydinh' / 'src'))

from src.middleware.config import (
    ZABBIX_API_PASSWORD, ZABBIX_API_USER, ZABBIX_SERVER_URL,
)
from src.pipeline.preprocessing import (
    DEFAULT_FEATURE_COLS, ZabbixPreprocessingPipeline,
)
from utils.zabbix_api import ZABBIX_MONITOR_ITEM_KEYS, ZabbixAPIClient

SPECS_PATH = PROJECT_ROOT / 'Users' / 'tonydinh' / 'src' / 'utils' / 'system_specs.json'

# Notes for each feature so the JSON stays human-readable.
NOTES = {
    'cpu_user_pct':            'User-mode CPU; busy-desktop workload',
    'cpu_system_pct':          'Kernel CPU overhead',
    'cpu_iowait_pct':          'Near zero unless disk is busy',
    'cpu_idle_pct':            'Remainder = 100 - user - system - iowait',
    'mem_used_pct':            'Memory usage; includes buffers/cache',
    'swap_used_pct':           'Swap pressure indicator',
    'disk_used_pct':           'Root partition fill',
    'disk_read_rate':          'Disk reads per second',
    'disk_write_rate':         'Disk writes per second',
    'net_in_bytes':            'Inbound network B/s',
    'net_out_bytes':           'Outbound network B/s',
    'tcp_established':         'Open TCP sessions',
    'tcp_syn_recv':            'Half-open SYNs (DDoS indicator if >>0)',
    'tcp_time_wait':           'Recently closed TCP sessions',
    'proc_num':                'Total processes (busy desktop ~1100+)',
    'ctx_switches':            'Context-switch rate (busy ~7K+)',
    'auth_fail_count':         'SSH/sudo Failed-password lines per 60s',
    'http_sqli_pattern_count': 'Apache log lines matching SQLi patterns / 60s',
    'http_5xx_count':          'Apache 5xx responses / 60s',
    'http_4xx_count':          'Apache 4xx responses / 60s',
    'http_req_rate':           'Apache total requests / 60s',
}


def parse_exclusions(values: list[str]) -> list[tuple[datetime, datetime]]:
    """Parse 'HH:MM-HH:MM' ranges into (start, end) datetimes for today."""
    today = datetime.now().date()
    out = []
    for v in values or []:
        a, b = v.split('-')
        start = datetime.combine(today, datetime.strptime(a.strip(), '%H:%M').time())
        end = datetime.combine(today, datetime.strptime(b.strip(), '%H:%M').time())
        out.append((start, end))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='Ubuntu-quannh')
    ap.add_argument('--minutes', type=int, default=240,
                    help='Lookback window for the baseline pull (default 4h).')
    ap.add_argument('--exclude', action='append', default=[],
                    help='HH:MM-HH:MM ranges (today) to drop, e.g. 03:10-03:30. '
                         'Repeatable. Use to remove known attack/test windows.')
    ap.add_argument('--zero-feature', action='append', default=['auth_fail_count',
                                                                 'http_sqli_pattern_count',
                                                                 'http_5xx_count'],
                    help='Features to force to mean=0,std=tiny in the baseline '
                         '(they should be ~0 during normal ops; non-zero indicates '
                         'an attack and should not pollute the normal cluster).')
    ap.add_argument('--dry-run', action='store_true',
                    help='Compute and print but do not write the JSON.')
    args = ap.parse_args()

    print(f'[fetch] host={args.host}  lookback={args.minutes}min  '
          f'excluding {len(args.exclude)} window(s)')

    # ── Pull live metrics ──────────────────────────────────────────
    api = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    api.login()
    try:
        df = api.fetch_latest_metrics(args.host, ZABBIX_MONITOR_ITEM_KEYS, minutes=args.minutes)
    finally:
        api.logout()

    if 'ts' in df.columns:
        df['ts'] = pd.to_datetime(df['ts'])

    print(f'[fetch] {len(df)} samples spanning '
          f'{df["ts"].min()} → {df["ts"].max()}')

    # Drop attack windows
    excl = parse_exclusions(args.exclude)
    for (s, e) in excl:
        before = len(df)
        df = df[~((df['ts'] >= s) & (df['ts'] <= e))]
        print(f'[exclude] {s.time()}–{e.time()}: dropped {before - len(df)} rows')

    # ── Derive friendly columns ───────────────────────────────────
    p = ZabbixPreprocessingPipeline()
    df = p.standardize_columns(df)
    df = p.derive_features(df)

    # ── Compute mean/std per feature, with IQR outlier filter ─────
    new_baseline: dict[str, dict] = {}
    print(f'\n  {"feature":25s} {"old_mean":>10} {"new_mean":>10} '
          f'{"new_std":>10} {"p05":>10} {"p95":>10}')
    print('  ' + '-' * 80)

    # Load existing JSON for diff
    with SPECS_PATH.open() as f:
        specs = json.load(f)
    old_baseline = specs.get('baseline', {})

    for col in DEFAULT_FEATURE_COLS:
        if col not in df.columns:
            print(f'  {col:25s} MISSING in fetched data — skipping')
            continue
        s = df[col].dropna()
        if len(s) < 5:
            print(f'  {col:25s} too few samples ({len(s)}) — skipping')
            continue

        if col in args.zero_feature:
            # Force-zero attack-indicator features so the synthetic
            # normal cluster has zero auth_fail / sqli / 5xx by default.
            mean, std = 0.0, max(1.0, float(s.std()) * 0.1)
            p05, p95 = 0.0, 0.0
        else:
            # IQR filter to exclude outliers (residual attack noise, etc.)
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            mask = (s >= q1 - 1.5 * iqr) & (s <= q3 + 1.5 * iqr)
            clean = s[mask]
            if len(clean) < 5:
                clean = s
            mean = float(clean.mean())
            std = float(clean.std() or 1.0)
            p05 = float(clean.quantile(0.05))
            p95 = float(clean.quantile(0.95))

        old_m = old_baseline.get(col, {}).get('mean', '—')
        try:
            old_str = f'{float(old_m):>10.2f}'
        except (ValueError, TypeError):
            old_str = f'{str(old_m):>10s}'
        print(f'  {col:25s} {old_str} {mean:>10.2f} {std:>10.2f} {p05:>10.2f} {p95:>10.2f}')

        new_baseline[col] = {
            'mean': round(mean, 4),
            'std':  round(std, 4),
            'p05':  round(p05, 4),
            'p95':  round(p95, 4),
            'note': NOTES.get(col, ''),
        }

    if args.dry_run:
        print('\n[dry-run] Not writing JSON.')
        return 0

    # ── Write back ────────────────────────────────────────────────
    specs['baseline'] = new_baseline
    specs['_calibrated_from'] = (
        f'live Zabbix {args.host} last {args.minutes}min '
        f'({datetime.now().isoformat(timespec="seconds")})'
    )
    specs['_last_updated'] = datetime.now().date().isoformat()

    backup = SPECS_PATH.with_suffix('.json.bak')
    backup.write_text(SPECS_PATH.read_text())
    SPECS_PATH.write_text(json.dumps(specs, indent=4))
    print(f'\n[ok] wrote {SPECS_PATH}  (backup at {backup.name})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
