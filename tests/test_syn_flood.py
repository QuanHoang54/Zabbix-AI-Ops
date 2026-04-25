"""
test_syn_flood.py
==================
Synthesizes hping3-style SYN-flood windows and verifies the active
XGBoost classifier (v8) labels them as ``ddos_flood``.

Why this test exists
--------------------
The 133 "ddos" rows captured in our real dataset
(data/captured/all.csv) are L7/HTTP floods (`tcp_syn_recv = 0`,
high `apache.req.rate`). The synthetic ddos_flood profile in
attack_dataset_seed.py couples elevated `tcp_syn_recv` with elevated
`http_req_rate`, so the model has effectively never seen a
**pure SYN flood** (tcp_syn_recv huge, http_req_rate ~0,
net_in only mildly elevated because each SYN packet is ~64 B).

Reproduces 5 hping3 traffic profiles:
  1. mild_VM_flood        — 600 SYN_RECV  (small VM, ~10 Kpps)
  2. medium_backlog_full  — 2 000 SYN_RECV (saturated kernel backlog)
  3. heavy_full_flood     — 10 000 SYN_RECV (somaxconn raised, full --flood)
  4. bursty_alternating   — 8 000 / 50 SYN_RECV alternating (bursts dip)
  5. tiny_net_kernel_drop — 1 200 SYN_RECV but net_in barely above baseline
                            (kernel drops most packets pre-NIC counter)

Pass criterion: each window must classify as ``ddos_flood`` post-gate.

Run:
    python tests\\test_syn_flood.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.middleware.predictor import (  # noqa: E402
    classify_attack, load_artifacts, load_classifier,
    load_model, load_scaler, predict, preprocess,
)

WINDOW_SIZE = 10
N_ROWS = 14  # need >= window_size + 1 rows for one+ window

# Mirrors src.models.xgboost_classifier._BASELINE_REF means
BASELINE: dict[str, float] = {
    'cpu_user_pct':            6.0,
    'cpu_system_pct':          3.0,
    'cpu_iowait_pct':          0.2,
    'cpu_idle_pct':           90.0,
    'mem_used_pct':           52.0,
    'swap_used_pct':           3.0,
    'disk_used_pct':          40.0,
    'disk_read_rate':          0.5,
    'disk_write_rate':         2.0,
    'net_in_bytes':         3500.0,
    'net_out_bytes':        3500.0,
    'tcp_established':        75.0,
    'tcp_syn_recv':          110.0,
    'tcp_time_wait':         190.0,
    'proc_num':              470.0,
    'ctx_switches':         2950.0,
    'auth_fail_count':         0.0,
    'http_sqli_pattern_count': 0.0,
    'http_5xx_count':          0.0,
    'http_4xx_count':          1.0,
    'http_req_rate':          12.0,
}


def _make_df(rng: np.random.Generator,
             feature_cols: list[str],
             syn_recv: np.ndarray,
             net_in_mult: float,
             cpu_system_boost: float,
             ctx_boost: float) -> pd.DataFrame:
    """Build N_ROWS rows for a single SYN-flood scenario.

    syn_recv : array of length N_ROWS — per-row tcp_syn_recv values.
    """
    rows = []
    for step in range(N_ROWS):
        row = {f: BASELINE.get(f, 0.0)
                  + rng.normal(0, max(BASELINE.get(f, 1.0) * 0.02, 0.01))
               for f in feature_cols}
        row['tcp_syn_recv']    = float(syn_recv[step])
        row['net_in_bytes']    = BASELINE['net_in_bytes'] * net_in_mult \
                                  + rng.normal(0, 200)
        row['net_out_bytes']   = BASELINE['net_out_bytes'] * 1.05 \
                                  + rng.normal(0, 100)
        row['cpu_system_pct']  = BASELINE['cpu_system_pct'] + cpu_system_boost \
                                  + rng.normal(0, 0.5)
        row['cpu_idle_pct']    = max(5.0,
                                  BASELINE['cpu_idle_pct'] - cpu_system_boost)
        row['ctx_switches']    = BASELINE['ctx_switches'] + ctx_boost \
                                  + rng.normal(0, 100)
        rows.append(row)
    df = pd.DataFrame(rows, columns=feature_cols)
    df.insert(0, 'ts', pd.date_range('2026-04-25 18:00:00',
                                     periods=N_ROWS, freq='60s'))
    return df


def _scenarios() -> list[tuple[str, np.ndarray, float, float, float]]:
    rng = np.random.default_rng(42)
    return [
        # (name, syn_recv per row, net_in_mult, cpu_system_boost, ctx_boost)
        ('mild_VM_flood',
         rng.normal(600, 60, N_ROWS).clip(400, 900),
         1.4, 8.0, 4_000.0),
        ('medium_backlog_full',
         rng.normal(2_000, 200, N_ROWS).clip(1_500, 2_800),
         1.8, 18.0, 8_000.0),
        ('heavy_full_flood',
         rng.normal(10_000, 800, N_ROWS).clip(7_000, 13_000),
         3.0, 35.0, 25_000.0),
        ('bursty_alternating',
         np.array([8000, 50, 7500, 80, 9000, 60, 8500, 40,
                   8800, 55, 9100, 70, 8200, 65], dtype=float),
         2.2, 22.0, 12_000.0),
        ('tiny_net_kernel_drop',
         rng.normal(1_200, 120, N_ROWS).clip(900, 1_600),
         1.05, 12.0, 5_000.0),
    ]


def _evaluate(df: pd.DataFrame, model, scaler, classifier, artifacts, device):
    feature_cols = artifacts['feature_cols']
    window_size  = artifacts['hyperparameters']['window_size']
    thresholds   = artifacts['thresholds']

    sequences, df_proc = preprocess(df, scaler, feature_cols, window_size)
    if len(sequences) == 0:
        return None

    raw_arr = df_proc[feature_cols].to_numpy()
    sequences_raw = np.array([raw_arr[i:i + window_size]
                              for i in range(len(raw_arr) - window_size + 1)])

    raw_pred = predict(model, sequences, device, thresholds)
    anom_idx = [i for i, p in enumerate(raw_pred) if p['is_anomaly']]
    score_max = float(max(p['anomaly_score'] for p in raw_pred))

    if not anom_idx:
        return {
            'attack_votes': Counter(),
            'raw_attack_votes': Counter(),
            'gated': 0,
            'avg_conf': 0.0,
            'n_windows': len(sequences),
            'n_anom': 0,
            'score_max': score_max,
        }

    seqs_anom = sequences[anom_idx]
    seqs_raw_anom = sequences_raw[anom_idx]
    atk = classify_attack(classifier, model, seqs_anom, device,
                          feature_cols, sequences_raw=seqs_raw_anom)

    votes = Counter()
    raw_votes = Counter()
    confs = []
    gated = 0
    for r in atk:
        votes[r['attack_type']] += 1
        raw_votes[r.get('raw_attack_type', r['attack_type'])] += 1
        confs.append(r['confidence'])
        if not r.get('signature_match', True):
            gated += 1
    return {
        'attack_votes': votes,
        'raw_attack_votes': raw_votes,
        'gated': gated,
        'avg_conf': float(np.mean(confs)) if confs else 0.0,
        'n_windows': len(sequences),
        'n_anom': len(anom_idx),
        'score_max': score_max,
    }


def main() -> int:
    print('=' * 78)
    print('  SYN-flood detection test (hping3 -S --flood pattern)')
    print('=' * 78)

    device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    artifacts  = load_artifacts()
    model      = load_model(artifacts, device=device)
    scaler     = load_scaler()
    classifier = load_classifier()
    feature_cols = artifacts['feature_cols']

    print(f'  XGB classes : {len(classifier.attack_types)}')
    print(f'  Window size : {artifacts["hyperparameters"]["window_size"]}')

    rng_master = np.random.default_rng(7)
    fail = 0
    scenarios = _scenarios()

    for name, syn, net_mult, cpu_boost, ctx_boost in scenarios:
        df = _make_df(rng_master, feature_cols, syn,
                      net_mult, cpu_boost, ctx_boost)
        res = _evaluate(df, model, scaler, classifier, artifacts, device)
        if res is None:
            print(f'\n[FAIL] {name}  -- preprocess returned 0 windows')
            fail += 1
            continue

        votes = res['attack_votes']
        total = sum(votes.values())
        correct = votes.get('ddos_flood', 0)
        ok = total > 0 and correct == total
        flag = 'PASS' if ok else 'FAIL'
        if not ok:
            fail += 1

        print(f'\n[{flag}] {name}')
        print(f'    syn_recv      : max={float(syn.max()):7.0f} '
              f'mean={float(syn.mean()):7.0f}'
              f'   (baseline mean=110, std=200)')
        print(f'    anom/windows  : {res["n_anom"]}/{res["n_windows"]}'
              f'   max_score={res["score_max"]:.2f}')
        print(f'    raw votes     : {dict(res["raw_attack_votes"])}')
        print(f'    post-gate     : {dict(votes)}')
        print(f'    avg_conf      : {res["avg_conf"]:.3f}'
              f'   gated={res["gated"]}')
        print(f'    expected ddos : {correct}/{total} '
              f'= {(100*correct/total) if total else 0:.0f}%')

    print('\n' + '=' * 78)
    if fail == 0:
        print(f'  PASS -- all {len(scenarios)} SYN-flood scenarios -> ddos_flood')
        return 0
    print(f'  FAIL -- {fail}/{len(scenarios)} scenarios misclassified')
    return 1


if __name__ == '__main__':
    sys.exit(main())
