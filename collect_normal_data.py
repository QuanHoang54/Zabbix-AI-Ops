"""
Collect Normal Workload Data from Zabbix
=========================================
Records real metric windows while you perform normal activities
(browsing, compiling, file operations, etc.) and saves them as
labeled "normal" training data for XGBoost.

Usage:
    # Record 30 windows (30 minutes) of normal activity:
    python collect_normal_data.py --windows 30

    # Record from a saved CSV instead of live Zabbix:
    python collect_normal_data.py --csv tests/sample_data/your_data.csv --windows 20

    # After collecting, retrain with the new data:
    python retrain_xgboost.py

The collected data is saved to:
    Users/tonydinh/src/data/normal_workload_collected.csv
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Users" / "tonydinh" / "src"))

from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier,
)
from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAME, FETCH_MINUTES,
)

OUTPUT_DIR = PROJECT_ROOT / "Users" / "tonydinh" / "src" / "data"
OUTPUT_FILE = OUTPUT_DIR / "normal_workload_collected.csv"


def collect_from_csv(csv_path, n_windows, window_size, scaler, feature_cols, model, device, thresholds):
    """Extract sliding windows from a CSV file."""
    df = pd.read_csv(csv_path)
    print(f"  CSV: {csv_path} ({len(df)} rows)")
    print(f"  Available windows: {len(df) - window_size + 1}")

    all_raw_rows = []
    window_scores = []

    for i in range(min(n_windows, len(df) - window_size + 1)):
        chunk = df.iloc[i:i + window_size].copy().reset_index(drop=True)
        seqs, df_proc = preprocess(chunk, scaler, feature_cols, window_size)
        if len(seqs) == 0:
            continue

        # Check anomaly score (reject if anomalous)
        preds = predict(model, seqs[-1:], device, thresholds)
        score = preds[0]['anomaly_score']
        sev = preds[0]['severity']

        ts_start = chunk['ts'].iloc[0]
        ts_end = chunk['ts'].iloc[-1]

        if sev in ('High', 'Disaster'):
            print(f"  Window {i:>3d}: {ts_start}→{ts_end}  score={score:.4f}  "
                  f"\033[31mSKIPPED ({sev})\033[0m")
            continue

        all_raw_rows.append(chunk)
        window_scores.append(score)
        print(f"  Window {i:>3d}: {ts_start}→{ts_end}  score={score:.4f}  ✓ {sev}")

    return all_raw_rows, window_scores


def collect_from_zabbix(n_windows, window_size, scaler, feature_cols, model, device, thresholds, interval):
    """Collect windows from live Zabbix API in real-time."""
    from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS

    zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    zapi.login()
    print(f"  Connected to {ZABBIX_SERVER_URL}")
    print(f"  Host: {ZABBIX_HOSTNAME}")
    print(f"  Collecting {n_windows} windows at {interval}s intervals...")
    print(f"  >>> Do your normal activities now! <<<\n")

    all_raw_rows = []
    window_scores = []

    try:
        for i in range(n_windows):
            ts = datetime.now().strftime('%H:%M:%S')
            try:
                df = zapi.fetch_latest_metrics(
                    ZABBIX_HOSTNAME, ZABBIX_MONITOR_ITEM_KEYS, minutes=FETCH_MINUTES,
                )
            except Exception as e:
                print(f"  [{ts}] Window {i+1}/{n_windows}: API error — {e}")
                time.sleep(interval)
                continue

            if len(df) < window_size:
                print(f"  [{ts}] Window {i+1}/{n_windows}: only {len(df)} rows (need {window_size})")
                time.sleep(interval)
                continue

            # Take last window_size rows
            chunk = df.tail(window_size).copy().reset_index(drop=True)
            seqs, _ = preprocess(chunk, scaler, feature_cols, window_size)
            if len(seqs) == 0:
                time.sleep(interval)
                continue

            preds = predict(model, seqs[-1:], device, thresholds)
            score = preds[0]['anomaly_score']
            sev = preds[0]['severity']

            if sev in ('High', 'Disaster'):
                print(f"  [{ts}] Window {i+1}/{n_windows}: score={score:.4f}  "
                      f"\033[31mSKIPPED ({sev} — looks anomalous)\033[0m")
            else:
                all_raw_rows.append(chunk)
                window_scores.append(score)
                print(f"  [{ts}] Window {i+1}/{n_windows}: score={score:.4f}  ✓ {sev} — saved")

            if i < n_windows - 1:
                time.sleep(interval)

    except KeyboardInterrupt:
        print(f"\n  Stopped early — collected {len(all_raw_rows)} windows")
    finally:
        zapi.logout()

    return all_raw_rows, window_scores


def main():
    parser = argparse.ArgumentParser(
        description='Collect normal workload data for XGBoost training',
    )
    parser.add_argument('--windows', type=int, default=30,
                        help='Number of windows to collect (default: 30)')
    parser.add_argument('--csv', type=str, default=None,
                        help='Extract from CSV instead of live Zabbix')
    parser.add_argument('--interval', type=int, default=60,
                        help='Seconds between live collections (default: 60)')
    parser.add_argument('--append', action='store_true',
                        help='Append to existing file instead of overwriting')
    args = parser.parse_args()

    import torch
    artifacts = load_artifacts()
    hp = artifacts['hyperparameters']
    feature_cols = artifacts['feature_cols']
    thresholds = artifacts['thresholds']
    window_size = hp['window_size']

    device = torch.device('cpu')
    model = load_model(artifacts, device=device)
    scaler = load_scaler()

    print("=" * 60)
    print("  Normal Workload Data Collector")
    print("=" * 60)
    print(f"  Window size:  {window_size} rows")
    print(f"  Target:       {args.windows} windows")
    print(f"  Mode:         {'CSV' if args.csv else 'Live Zabbix'}")
    print(f"  Output:       {OUTPUT_FILE}")
    print(f"  Note:         High/Disaster windows auto-rejected")
    print()

    if args.csv:
        raw_rows, scores = collect_from_csv(
            args.csv, args.windows, window_size, scaler, feature_cols,
            model, device, thresholds,
        )
    else:
        raw_rows, scores = collect_from_zabbix(
            args.windows, window_size, scaler, feature_cols,
            model, device, thresholds, args.interval,
        )

    if not raw_rows:
        print("\n  No windows collected!")
        return

    # Combine all raw data rows (some may overlap)
    df_all = pd.concat(raw_rows, ignore_index=True)
    df_all = df_all.drop_duplicates(subset=['ts']).sort_values('ts').reset_index(drop=True)

    # Save
    if args.append and OUTPUT_FILE.exists():
        df_existing = pd.read_csv(OUTPUT_FILE)
        df_all = pd.concat([df_existing, df_all], ignore_index=True)
        df_all = df_all.drop_duplicates(subset=['ts']).sort_values('ts').reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(OUTPUT_FILE, index=False)

    print(f"\n{'=' * 60}")
    print(f"  Collected: {len(raw_rows)} windows ({len(df_all)} unique rows)")
    print(f"  Scores:    min={min(scores):.4f}  max={max(scores):.4f}  mean={np.mean(scores):.4f}")
    print(f"  Saved to:  {OUTPUT_FILE}")
    print(f"\n  Next step: python retrain_xgboost.py")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
