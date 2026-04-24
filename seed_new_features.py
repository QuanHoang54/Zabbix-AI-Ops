#!/usr/bin/env python3
"""
Seed New Features onto Existing Zabbix CSV Data
===================================================
Appends synthetically generated columns for the new monitoring items
to existing real CSV data files.  The new columns are correlated with
existing features using domain-knowledge models.

New features (10 total):

  Network / process / auth (added for DDoS + brute_force detection):
    1. net.tcp.count[,ESTABLISHED]   → tcp_established
    2. net.tcp.count[,SYN_RECV]      → tcp_syn_recv
    3. net.tcp.count[,TIME_WAIT]     → tcp_time_wait
    4. proc.num[]                    → proc_num
    5. system.cpu.switches           → ctx_switches
    6. log.count[auth.log,...]       → auth_fail_count

  Apache access-log (added for SQL Injection detection):
    7. log.count[apache other_vhosts_access.log, SQLi tokens]  → http_sqli_pattern_count
    8. log.count[apache other_vhosts_access.log, " 5xx "]      → http_5xx_count
    9. log.count[apache other_vhosts_access.log, " 4xx "]      → http_4xx_count
   10. log.count[apache other_vhosts_access.log, .]            → http_req_rate

Usage:
    # Seed all real CSV files in Users/tonydinh/src/data/:
    python seed_new_features.py

    # Seed a specific CSV:
    python seed_new_features.py --csv path/to/file.csv

    # Seed + also update test sample_data/:
    python seed_new_features.py --include-tests

    # Dry run (preview without writing):
    python seed_new_features.py --dry-run

    # Force re-seed (strip old columns, regenerate):
    python seed_new_features.py --reseed
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent

# ── Raw column names that match the Zabbix agent item keys ─────────
# These MUST match src/pipeline/preprocessing.ZABBIX_COLUMN_MAP exactly
# so that the seeded CSVs round-trip through the pipeline correctly.
NEW_RAW_COLUMNS = [
    'net.tcp.count[,ESTABLISHED]',
    'net.tcp.count[,SYN_RECV]',
    'net.tcp.count[,TIME_WAIT]',
    'proc.num[]',
    'system.cpu.switches',
    'log.count[/var/log/auth.log,"Failed password",60]',
    # Apache access log — SQL injection detection
    'log.count[/var/log/apache2/other_vhosts_access.log,"(?i)(union|select|0x|--|/\\*|xp_|sleep\\(|benchmark\\(|or 1=1|%27|%22)",60,,skip,,]',
    'log.count[/var/log/apache2/other_vhosts_access.log,"\\" 5[0-9]{2} ",60,,skip,,]',
    'log.count[/var/log/apache2/other_vhosts_access.log,"\\" 4[0-9]{2} ",60,,skip,,]',
    'log.count[/var/log/apache2/other_vhosts_access.log,,60,,skip,,]',
]

# ── Friendly names after column mapping ──────────────────────────────
NEW_FRIENDLY_NAMES = [
    'tcp_established',
    'tcp_syn_recv',
    'tcp_time_wait',
    'proc_num',
    'ctx_switches',
    'auth_fail_count',
    'http_sqli_pattern_count',
    'http_5xx_count',
    'http_4xx_count',
    'http_req_rate',
]

# ── Column mapping for existing features (to compute correlations) ──
EXISTING_MAP = {
    'system.cpu.util[,user]': 'cpu_user_pct',
    'system.cpu.util[,system]': 'cpu_system_pct',
    'system.cpu.util[,iowait]': 'cpu_iowait_pct',
    'system.cpu.util[,idle]': 'cpu_idle_pct',
    'vm.memory.size[available]': 'mem_available_bytes',
    'vm.memory.size[total]': 'mem_total_bytes',
    'net.if.in["ens33"]': 'net_in_bytes',
    'net.if.out["ens33"]': 'net_out_bytes',
}


def seed_features(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Add 6 new synthetic columns to an existing Zabbix DataFrame.

    Uses domain-knowledge correlation models based on real Linux system
    behavior.  All values are physically plausible for the Ubuntu-quannh
    host (4 cores, 3.78 GB RAM, 1Gbps NIC).

    Parameters
    ----------
    df : pd.DataFrame
        Existing Zabbix CSV data with raw column names.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame with 6 new columns appended.
    """
    rng = np.random.default_rng(seed)
    n = len(df)

    # ── Resolve existing feature values ──────────────────────────────
    # Try both raw and friendly names for each feature
    def _get_col(raw_key, friendly_name):
        if raw_key in df.columns:
            return df[raw_key].values.astype(float)
        if friendly_name in df.columns:
            return df[friendly_name].values.astype(float)
        return None

    cpu_user = _get_col('system.cpu.util[,user]', 'cpu_user_pct')
    cpu_system = _get_col('system.cpu.util[,system]', 'cpu_system_pct')
    cpu_idle = _get_col('system.cpu.util[,idle]', 'cpu_idle_pct')
    net_in = _get_col('net.if.in["ens33"]', 'net_in_bytes')
    net_out = _get_col('net.if.out["ens33"]', 'net_out_bytes')

    if cpu_user is None or net_in is None:
        raise ValueError("CSV missing required columns (cpu_user, net_in)")

    # Fill NaN values before computing correlations
    cpu_user = np.nan_to_num(cpu_user, nan=8.0)
    cpu_system = np.nan_to_num(cpu_system, nan=3.0) if cpu_system is not None else np.zeros(n)
    cpu_idle = np.nan_to_num(cpu_idle, nan=89.0) if cpu_idle is not None else np.full(n, 89.0)
    net_in = np.nan_to_num(net_in, nan=3500.0)
    net_out = np.nan_to_num(net_out, nan=3500.0) if net_out is not None else np.zeros(n)

    cpu_total = 100.0 - cpu_idle

    # ── 1. tcp_established ───────────────────────────────────────────
    # Real data: mean=74.5, std=43, median=64, p05=63, p95=90, max=462
    # 65% stale rows.  Correlated with net_in (r=0.21), cpu_sys (r=0.42).
    # Mostly stable around 64, with occasional spikes to 200-460.
    net_total = net_in + net_out
    net_normalized = np.clip(net_total / 50000.0, 0, 1)  # normalize to [0,1]

    tcp_est_base = 64.0
    tcp_est_signal = tcp_est_base + 50.0 * net_normalized + 1.5 * cpu_system
    tcp_est_noise = rng.normal(0, 5, n)
    # Occasional spikes (like real data — 95th percentile jumps)
    spike_mask = rng.random(n) < 0.05
    tcp_est_noise[spike_mask] += rng.uniform(50, 400, spike_mask.sum())

    tcp_established = np.zeros(n)
    tcp_established[0] = tcp_est_signal[0] + tcp_est_noise[0]
    for i in range(1, n):
        # High AR(1) = 0.85 → stale 65% of the time (matches real)
        tcp_established[i] = 0.85 * tcp_established[i - 1] + 0.15 * (tcp_est_signal[i] + tcp_est_noise[i])
    tcp_established = np.clip(tcp_established, 5, 500).astype(int)

    # ── 2. tcp_syn_recv ──────────────────────────────────────────────
    # Real data: mean=112.5, std=210, median=0, 77% zeros, p95=513, max=516
    # Bursty — mostly 0, then jumps to 400-516 in bursts.
    # Strongly correlated with net_in (r=0.92) and cpu_user (r=0.76).
    # This is normal background internet scanning, NOT attacks.
    tcp_syn_recv = np.zeros(n)
    # 77% of rows are 0; bursts correlate with network activity
    burst_prob = 0.05 + 0.18 * net_normalized  # ~23% chance overall when active
    burst_mask = rng.random(n) < burst_prob
    tcp_syn_recv[burst_mask] = rng.uniform(100, 516, burst_mask.sum())
    # AR(1) for temporal clustering (bursts last several minutes)
    for i in range(1, n):
        if tcp_syn_recv[i] == 0 and tcp_syn_recv[i-1] > 0 and rng.random() < 0.6:
            tcp_syn_recv[i] = tcp_syn_recv[i-1] * rng.uniform(0.8, 1.1)
    tcp_syn_recv = np.clip(tcp_syn_recv, 0, 520).astype(int)

    # ── 3. tcp_time_wait ─────────────────────────────────────────────
    # Real data: mean=189.8, std=174, median=168, p05=72, p95=251, max=2341
    # 58% stale.  Weakly correlated with others.  Occasionally spikes to 2000+.
    tw_base = 168.0
    tw_signal = tw_base + 20.0 * net_normalized + 1.0 * cpu_system
    tw_noise = rng.normal(0, 15, n)
    # Occasional high spikes (rare, like real data max=2341)
    tw_spike_mask = rng.random(n) < 0.02
    tw_noise[tw_spike_mask] += rng.uniform(200, 2200, tw_spike_mask.sum())

    tcp_time_wait = np.zeros(n)
    tcp_time_wait[0] = tw_signal[0] + tw_noise[0]
    for i in range(1, n):
        tcp_time_wait[i] = 0.80 * tcp_time_wait[i - 1] + 0.20 * (tw_signal[i] + tw_noise[i])
    tcp_time_wait = np.clip(tcp_time_wait, 40, 2500).astype(int)

    # ── 4. proc_num ──────────────────────────────────────────────────
    # Real data: mean=467.6, std=78, median=417, p05=412, p95=564, max=925
    # 64% stale.  Correlated with cpu_user (r=0.75), cpu_idle (r=-0.80).
    # Mostly sits at 414-417, with prolonged elevated periods at 540-565.
    proc_base = 415.0
    proc_cpu_factor = 2.0 * cpu_total  # strong correlation with CPU
    proc_noise = rng.normal(0, 8, n)

    proc_num = np.zeros(n)
    proc_num[0] = proc_base + proc_cpu_factor[0] + proc_noise[0]
    for i in range(1, n):
        proc_num[i] = 0.92 * proc_num[i - 1] + 0.08 * (proc_base + proc_cpu_factor[i] + proc_noise[i])
    proc_num = np.clip(proc_num, 350, 950).astype(int)

    # ── 5. ctx_switches ──────────────────────────────────────────────
    # Real data: mean=2952, std=2247, median=1567, p05=985, p95=7224, max=22120
    # 44% stale.  Strongly correlated with cpu_sys (r=0.78), cpu_user (r=0.66).
    ctx_base = 800.0
    ctx_cpu_signal = 50.0 * cpu_user + 120.0 * cpu_system  # cpu_sys dominates
    ctx_net_signal = 0.01 * net_total
    ctx_noise = rng.normal(0, 300, n)

    ctx_switches = np.zeros(n)
    ctx_switches[0] = ctx_base + ctx_cpu_signal[0] + ctx_net_signal[0] + ctx_noise[0]
    for i in range(1, n):
        ctx_switches[i] = (0.6 * ctx_switches[i - 1]
                           + 0.4 * (ctx_base + ctx_cpu_signal[i] + ctx_net_signal[i] + ctx_noise[i]))
    ctx_switches = np.clip(ctx_switches, 500, 25000).astype(int)

    # ── 6. auth_fail_count ───────────────────────────────────────────
    # Real data: mean=1.37, std=4.58, median=0, 68% zeros, p95=8, max=77
    # NOT always zero — background SSH scanner noise is normal.
    # Weakly correlated with cpu (r=0.40), mostly independent.
    auth_fail_count = np.zeros(n, dtype=float)
    # 68% zeros, 32% have some failures (1-8 typically, rare spikes to 77)
    fail_mask = rng.random(n) < 0.32
    auth_fail_count[fail_mask] = rng.exponential(2.5, fail_mask.sum())
    # Rare larger spikes (scanner bursts)
    big_spike_mask = rng.random(n) < 0.01
    auth_fail_count[big_spike_mask] = rng.uniform(20, 80, big_spike_mask.sum())
    auth_fail_count = np.clip(auth_fail_count, 0, 100).astype(int)

    # ── 7-10. Apache access-log features (SQL Injection detection) ───
    # All four features should be near ZERO under normal conditions
    # (a quiet test machine that doesn't host a busy public web app).
    # During a SQL-injection demo the attack data REPLACES these with
    # high values; the synthetic "normal" baseline below trains the
    # LSTM autoencoder so that the SQLi spike produces a large
    # reconstruction error and is flagged as anomaly.
    #
    # Real-world calibration (idle Apache vhost serving /index.php):
    # - http_sqli_pattern_count: ~0 always — humans don't type SQL keywords
    # - http_5xx_count:          ~0, occasional 1-2 from misconfigs
    # - http_4xx_count:          ~0-3 from missing favicon, robots.txt scans
    # - http_req_rate:           ~5-30 req/min from monitoring + occasional visits

    # http_sqli_pattern_count — almost always zero
    http_sqli_pattern_count = np.zeros(n, dtype=float)
    # 1% chance of a tiny match (false positive from URL containing 'select' etc)
    fp_mask = rng.random(n) < 0.01
    http_sqli_pattern_count[fp_mask] = rng.integers(1, 4, fp_mask.sum())

    # http_5xx_count — occasional server errors from real misbehaviour
    http_5xx_count = np.zeros(n, dtype=float)
    err5_mask = rng.random(n) < 0.05
    http_5xx_count[err5_mask] = rng.integers(1, 4, err5_mask.sum())
    # rare bigger spike when a backend hiccups
    big5_mask = rng.random(n) < 0.005
    http_5xx_count[big5_mask] = rng.integers(10, 30, big5_mask.sum())

    # http_4xx_count — slightly more common (404 from missing assets, scanners)
    http_4xx_count = rng.poisson(2.0, n).astype(float)
    # rare larger spike from a scanner brushing the host
    scan_mask = rng.random(n) < 0.01
    http_4xx_count[scan_mask] += rng.integers(15, 60, scan_mask.sum())

    # http_req_rate — modest steady stream of monitoring + casual hits
    # Correlates very weakly with net_in (web traffic adds to net activity).
    req_base = 8.0 + 5.0 * np.clip(net_in / 5000.0, 0, 5)
    http_req_rate = rng.poisson(np.clip(req_base, 1, 200), n).astype(float)
    # Occasional short bursts of visitors (e.g. someone refreshing)
    burst_mask = rng.random(n) < 0.03
    http_req_rate[burst_mask] += rng.integers(20, 80, burst_mask.sum())

    http_sqli_pattern_count = np.clip(http_sqli_pattern_count, 0, 6000).astype(int)
    http_5xx_count          = np.clip(http_5xx_count,          0, 2000).astype(int)
    http_4xx_count          = np.clip(http_4xx_count,          0, 3000).astype(int)
    http_req_rate           = np.clip(http_req_rate,           0, 10000).astype(int)

    # ── Append columns ───────────────────────────────────────────────
    result = df.copy()
    result['net.tcp.count[,ESTABLISHED]'] = tcp_established
    result['net.tcp.count[,SYN_RECV]'] = tcp_syn_recv
    result['net.tcp.count[,TIME_WAIT]'] = tcp_time_wait
    result['proc.num[]'] = proc_num
    result['system.cpu.switches'] = ctx_switches
    result['log.count[/var/log/auth.log,"Failed password",60]'] = auth_fail_count
    result['log.count[/var/log/apache2/other_vhosts_access.log,"(?i)(union|select|0x|--|/\\*|xp_|sleep\\(|benchmark\\(|or 1=1|%27|%22)",60,,skip,,]'] = http_sqli_pattern_count
    result['log.count[/var/log/apache2/other_vhosts_access.log,"\\" 5[0-9]{2} ",60,,skip,,]'] = http_5xx_count
    result['log.count[/var/log/apache2/other_vhosts_access.log,"\\" 4[0-9]{2} ",60,,skip,,]'] = http_4xx_count
    result['log.count[/var/log/apache2/other_vhosts_access.log,,60,,skip,,]'] = http_req_rate

    return result


def process_csv(csv_path: Path, dry_run: bool = False, seed: int = 42,
                reseed: bool = False) -> bool:
    """Seed new features into a single CSV file.

    Returns True if file was processed successfully.
    """
    print(f"\n{'─' * 60}")
    print(f"  File: {csv_path.name}")

    df = pd.read_csv(csv_path)
    print(f"  Rows: {len(df):,}  Columns: {len(df.columns)}")

    # Handle already-seeded files
    if any(col in df.columns for col in NEW_RAW_COLUMNS):
        if reseed:
            cols_to_drop = [c for c in NEW_RAW_COLUMNS if c in df.columns]
            df = df.drop(columns=cols_to_drop)
            print(f"  RESEED — stripped {len(cols_to_drop)} old columns → {len(df.columns)} cols")
        else:
            print(f"  SKIPPED — already contains new columns (use --reseed)")
            return False

    # Check required columns exist
    has_raw = 'system.cpu.util[,user]' in df.columns
    has_friendly = 'cpu_user_pct' in df.columns
    if not has_raw and not has_friendly:
        print(f"  SKIPPED — missing required CPU columns")
        return False

    # Seed
    try:
        df_seeded = seed_features(df, seed=seed)
    except ValueError as e:
        print(f"  SKIPPED — {e}")
        return False
    print(f"  Added: {len(NEW_RAW_COLUMNS)} new columns → total {len(df_seeded.columns)}")

    # Preview stats for new columns
    for raw_col, friendly in zip(NEW_RAW_COLUMNS, NEW_FRIENDLY_NAMES):
        col_data = df_seeded[raw_col]
        print(f"    {friendly:20s}: mean={col_data.mean():>10.1f}  "
              f"std={col_data.std():>8.1f}  "
              f"min={col_data.min():>8.0f}  max={col_data.max():>8.0f}")

    if dry_run:
        print(f"  DRY RUN — not saved")
    else:
        df_seeded.to_csv(csv_path, index=False)
        print(f"  SAVED → {csv_path}")

    return True


def main():
    parser = argparse.ArgumentParser(description="Seed 6 new features onto existing Zabbix CSVs")
    parser.add_argument('--csv', type=str, help="Seed a specific CSV file")
    parser.add_argument('--include-tests', action='store_true',
                        help="Also seed test sample_data/ files")
    parser.add_argument('--dry-run', action='store_true',
                        help="Preview without writing files")
    parser.add_argument('--reseed', action='store_true',
                        help="Strip old seeded columns and re-seed with updated stats")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Seed New Features — Append 6 Synthetic Columns")
    print("=" * 60)
    print(f"\n  New items:")
    for raw, friendly in zip(NEW_RAW_COLUMNS, NEW_FRIENDLY_NAMES):
        print(f"    {friendly:20s} ← {raw}")

    files_to_process = []

    if args.csv:
        files_to_process.append(Path(args.csv))
    else:
        # All real data CSVs
        data_dir = PROJECT_ROOT / 'Users' / 'tonydinh' / 'src' / 'data'
        for csv_file in sorted(data_dir.glob('zabbix_*.csv')):
            files_to_process.append(csv_file)

        if args.include_tests:
            test_dir = PROJECT_ROOT / 'tests' / 'sample_data'
            for csv_file in sorted(test_dir.glob('zabbix_*.csv')):
                files_to_process.append(csv_file)

    if not files_to_process:
        print("\n  No CSV files found.")
        return

    print(f"\n  Files to process: {len(files_to_process)}")

    success = 0
    for csv_path in files_to_process:
        if process_csv(csv_path, dry_run=args.dry_run, seed=args.seed,
                      reseed=args.reseed):
            success += 1

    print(f"\n{'=' * 60}")
    mode = "previewed" if args.dry_run else "seeded"
    print(f"  Done: {success}/{len(files_to_process)} files {mode}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
