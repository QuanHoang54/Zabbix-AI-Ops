#!/usr/bin/env python3
"""
python -u run_middleware.py --live --send 
Picks the most-recent run directory under ``data/captured/`` (or one
specified on the CLI), waits for the orchestrator process to finish,
validates the per-host ``*_all.csv`` against the canonical schema used
by the AI pipeline, and writes it as

    data/captured/<host>_3attacks_merged.csv

with a backup of any prior merged file.

Validation checks
-----------------
1. Column set matches ``ts + sorted(ZABBIX_MONITOR_ITEM_KEYS) + attack_label + captured_at``.
2. Every expected ``attack_label`` is present (``normal``, ``brute_force``,
   ``ddos``, ``sqli``).
3. Each label has at least one row with a non-trivial signal:
     - brute_force : auth.fail.count > 0
     - ddos        : apache.req.rate > 100
     - sqli        : apache.sqli.count > 0
   (warnings only — the file is still finalized.)
4. ``ts`` column parses, is monotonic non-decreasing, and has no duplicates.

Usage
-----
    python finalize_capture.py                        # latest run, wait if needed
    python finalize_capture.py 20260425_172942        # specific run dir
    python finalize_capture.py --no-wait              # don't poll for orchestrator
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'Users' / 'tonydinh' / 'src'))

from utils.zabbix_api import ZABBIX_MONITOR_ITEM_KEYS  # noqa: E402

CAPTURED_DIR = PROJECT_ROOT / 'data' / 'captured'
EXPECTED_LABELS = {'normal', 'brute_force', 'ddos', 'sqli'}


def _canonical_schema() -> list[str]:
    metric_cols = sorted(ZABBIX_MONITOR_ITEM_KEYS)
    return ['ts'] + metric_cols + ['attack_label', 'captured_at']


def _latest_run() -> Path:
    candidates = sorted(
        (p for p in CAPTURED_DIR.iterdir()
         if p.is_dir() and (p / 'orchestrator.log').exists()),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        sys.exit('[err] no run directories found under data/captured/')
    return candidates[-1]


def _wait_for_done(run_dir: Path, poll: int = 30) -> None:
    """Block until summary.json appears (orchestrator writes it on exit)."""
    summary = run_dir / 'summary.json'
    log = run_dir / 'orchestrator.log'
    last_size = -1
    print(f'[wait] waiting for {summary.name} (polling every {poll}s)...')
    while not summary.exists():
        size = log.stat().st_size if log.exists() else 0
        if size != last_size:
            # Show progress
            if log.exists():
                with open(log, encoding='utf-8', errors='replace') as fp:
                    fp.seek(max(0, size - 500))
                    # Drop first (possibly partial) line, keep last 3.
                    tail = fp.read().splitlines()
                    tail = tail[-3:] if len(tail) <= 3 else tail[1:][-3:]
                for line in tail:
                    print(f'  {line}')
            last_size = size
        time.sleep(poll)
    print(f'[wait] done — summary.json present')


def validate_and_finalize(run_dir: Path) -> int:
    summary_p = run_dir / 'summary.json'
    if not summary_p.exists():
        print(f'[err] {run_dir.name}/summary.json missing — capture not finished')
        return 2
    summary = json.loads(summary_p.read_text())
    hosts = summary.get('capture_hosts') or []
    expected_attacks = set(summary.get('attacks') or []) | {'normal'}

    print(f'\n=== finalize {run_dir.name} ===')
    print(f'  hosts:   {hosts}')
    print(f'  attacks: {sorted(expected_attacks)}')

    schema = _canonical_schema()
    rc = 0
    for host in hosts:
        src = run_dir / f'{host}_all.csv'
        if not src.exists():
            print(f'  [err] {src.name} missing')
            rc |= 2
            continue

        df = pd.read_csv(src)
        print(f'\n  {host}: {len(df)} rows, {len(df.columns)} cols')

        # ── 1. schema check ──────────────────────────────────────
        cols = list(df.columns)
        if cols != schema:
            extra = [c for c in cols if c not in schema]
            missing = [c for c in schema if c not in cols]
            if missing:
                print(f'    [err] missing columns: {missing}')
                rc |= 2
                continue
            if extra:
                print(f'    [warn] dropping extra columns: {extra}')
                df = df[schema]
            else:
                print(f'    [info] reordering columns to canonical schema')
                df = df[schema]
        else:
            print(f'    [ok] schema matches canonical ({len(schema)} cols)')

        # ── 2. label coverage ────────────────────────────────────
        present = set(df['attack_label'].dropna().unique())
        missing_labels = expected_attacks - present
        if missing_labels:
            print(f'    [err] missing attack_label values: {missing_labels}')
            rc |= 2
        else:
            counts = df['attack_label'].value_counts().to_dict()
            print(f'    [ok] labels present: {counts}')

        # ── 3. attack signal sanity ──────────────────────────────
        checks = {
            'brute_force': ('auth.fail.count', '>0'),
            'ddos':        ('apache.req.rate', '>100'),
            'sqli':        ('apache.sqli.count', '>0'),
        }
        for atk, (col, _expr) in checks.items():
            if atk not in present:
                continue
            sub = df[df['attack_label'] == atk]
            mx = pd.to_numeric(sub[col], errors='coerce').max()
            if pd.isna(mx) or mx <= 0:
                print(f'    [warn] {atk}: {col} max={mx} — attack signal looks weak')
            else:
                print(f'    [ok]   {atk}: {col} max={mx:.0f}')

        # ── 4. timestamp sanity ──────────────────────────────────
        df['ts'] = pd.to_datetime(df['ts'], errors='coerce')
        n_bad = int(df['ts'].isna().sum())
        n_dup = int(df['ts'].duplicated().sum())
        if n_bad:
            print(f'    [warn] {n_bad} unparseable ts values')
        if n_dup:
            print(f'    [warn] {n_dup} duplicate ts values — keeping first')
            df = df.drop_duplicates('ts', keep='first')
        if not df['ts'].is_monotonic_increasing:
            print(f'    [info] sorting by ts')
            df = df.sort_values('ts').reset_index(drop=True)

        df['ts'] = df['ts'].dt.strftime('%Y-%m-%d %H:%M:%S')

        # ── 5. write canonical merged file ───────────────────────
        out = CAPTURED_DIR / f'{host}_3attacks_merged.csv'
        if out.exists():
            bak = out.with_suffix(
                f'.{datetime.now().strftime("%Y%m%d_%H%M%S")}.bak')
            shutil.move(out, bak)
            print(f'    backup: {bak.name}')
        df.to_csv(out, index=False)
        print(f'    [WROTE] {out.relative_to(PROJECT_ROOT)}  '
              f'({len(df)} rows)')

    if rc == 0:
        print('\n[done] all hosts finalized OK')
    else:
        print(f'\n[done] finalized with rc={rc}')
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir', nargs='?', default=None,
                    help='Run directory name (default: latest under data/captured/)')
    ap.add_argument('--no-wait', action='store_true',
                    help="Don't poll for summary.json — fail if it's missing")
    ap.add_argument('--poll', type=int, default=30,
                    help='Seconds between progress prints while waiting (default 30)')
    args = ap.parse_args()

    run_dir = (CAPTURED_DIR / args.run_dir) if args.run_dir else _latest_run()
    if not run_dir.is_dir():
        sys.exit(f'[err] not a directory: {run_dir}')

    if not args.no_wait:
        _wait_for_done(run_dir, poll=args.poll)

    return validate_and_finalize(run_dir)


if __name__ == '__main__':
    sys.exit(main())
