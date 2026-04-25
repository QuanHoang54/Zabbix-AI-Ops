#!/usr/bin/env python3
"""Per-host baseline calibration — Tier-2 fix for distribution drift.

Collects N "known normal" minutes from each configured host, runs the LSTM
to compute reconstruction errors, and stores the median as a per-host
offset under ``models/baselines/<hostname>.json``. The runner subtracts
this offset from the live score before severity classification.

Usage:
    python calibrate_baseline.py                 # all hosts in ZABBIX_HOSTNAMES
    python calibrate_baseline.py --minutes 30
    python calibrate_baseline.py --host Ubuntu-quannh --minutes 15
    python calibrate_baseline.py --method p75    # median (default), p75, mean

Run this when:
  * Adding a new host to monitoring.
  * Performance/false-alarm rate changes after a host workload shift.
  * After model retraining.

Safe to re-run; existing baseline files are overwritten with the latest.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'Users' / 'tonydinh' / 'src'))

import numpy as np
import torch

from src.middleware.baseline import HostBaselineRegistry
from src.middleware.config import (
    ZABBIX_API_PASSWORD, ZABBIX_API_USER, ZABBIX_HOSTNAMES, ZABBIX_SERVER_URL,
)
from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
)
from utils.zabbix_api import ZABBIX_MONITOR_ITEM_KEYS, ZabbixAPIClient


def _aggregate(values, method: str) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    if method == 'median':
        return float(np.median(arr))
    if method == 'mean':
        return float(np.mean(arr))
    if method.startswith('p'):
        return float(np.percentile(arr, float(method[1:])))
    raise ValueError(f"unknown method: {method}")


def calibrate_host(zapi, hostname: str, minutes: int, method: str,
                   model, scaler, feature_cols, window_size, device):
    print(f"\n  → {hostname}: fetching last {minutes} min of metrics …")
    df = zapi.fetch_latest_metrics(hostname, ZABBIX_MONITOR_ITEM_KEYS, minutes=minutes)
    seqs, _ = preprocess(df, scaler, feature_cols, window_size)
    if seqs.size == 0:
        print(f"     [skip] no sequences (need at least {window_size} samples)")
        return None
    preds = predict(model, seqs, device, thresholds={'warning': 0, 'high': 0, 'disaster': 0})
    scores = [p['anomaly_score'] for p in preds]
    offset = _aggregate(scores, method)
    print(f"     {len(scores)} sequences  "
          f"min={min(scores):.4f}  median={np.median(scores):.4f}  "
          f"p75={np.percentile(scores,75):.4f}  max={max(scores):.4f}  "
          f"→ offset({method})={offset:.4f}")
    return {
        'offset': offset,
        'method': method,
        'n_samples': len(scores),
        'raw_min': float(min(scores)),
        'raw_max': float(max(scores)),
        'raw_mean': float(np.mean(scores)),
        'window_minutes': minutes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--minutes', type=int, default=30,
                    help='Minutes of historical data to use (default: 30)')
    ap.add_argument('--host', action='append', default=None,
                    help='Limit to one host (repeatable). Default: all ZABBIX_HOSTNAMES')
    ap.add_argument('--method', default='median', choices=['median', 'mean',
                    'p25', 'p50', 'p75', 'p90', 'p95'],
                    help='Aggregation for the offset (default: median)')
    args = ap.parse_args()

    hosts = args.host or list(ZABBIX_HOSTNAMES)
    if not hosts:
        print("No hosts configured. Set ZABBIX_HOSTNAMES or pass --host."); return 1

    print("=" * 70)
    print("  Per-host baseline calibration")
    print("=" * 70)
    print(f"  Hosts:    {hosts}")
    print(f"  Window:   {args.minutes} minutes")
    print(f"  Method:   {args.method}")

    art = load_artifacts()
    hp, fc = art['hyperparameters'], art['feature_cols']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(art, device=device)
    scaler = load_scaler()
    registry = HostBaselineRegistry()

    zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    zapi.login()
    try:
        results = {}
        for h in hosts:
            try:
                meta = calibrate_host(zapi, h, args.minutes, args.method,
                                       model, scaler, fc, hp['window_size'], device)
            except Exception as exc:
                print(f"     [ERROR] {h}: {exc}")
                meta = None
            if meta:
                path = registry.save(h, meta['offset'], **{k: v for k, v in meta.items() if k != 'offset'})
                print(f"     saved → {path}")
                results[h] = meta['offset']
    finally:
        zapi.logout()

    print("\n" + "=" * 70)
    print(f"  Done. Calibrated {len(results)}/{len(hosts)} host(s).")
    if results:
        for h, off in results.items():
            print(f"    {h:30s} offset={off:.4f}")
    print("=" * 70)
    return 0


if __name__ == '__main__':
    sys.exit(main())
