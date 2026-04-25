"""
Brute-force attack demo — runs the AI pipeline on Ubuntu-quannh's CURRENT
metrics and prints what the LSTM autoencoder + XGBoost classifier see.

Designed to be run RIGHT AFTER (or during) `simulate_brute_force.py`.

Output sections:
  1. Live Zabbix snapshot — `auth.fail.count` over the last 10 min so the
     reviewer can see the spike themselves.
  2. LSTM reconstruction error per inference window (raw, no baseline
     subtraction) → severity by configured thresholds.
  3. Top-3 features driving the recon error → `auth_fail_count` should
     dominate during the attack, proving the model "sees" the right signal.
  4. XGBoost classification: attack_type + confidence over all 11 classes.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'Users' / 'tonydinh' / 'src'))

import numpy as np
import torch

from src.middleware import config as cfg
from src.middleware.predictor import (
    classify_attack,
    compute_feature_attribution,
    load_artifacts,
    load_classifier,
    load_model,
    load_scaler,
    predict,
    preprocess,
)
from utils.zabbix_api import ZABBIX_MONITOR_ITEM_KEYS, ZabbixAPIClient


HOSTNAME = 'Ubuntu-quannh'
LOOKBACK_MIN = 10


def banner(title: str, width: int = 78) -> None:
    print('\n' + '=' * width)
    print(f'  {title}')
    print('=' * width)


def main() -> int:
    banner('SSH Brute-Force Detection — Live Pipeline Demo')
    print(f'  Target host : {HOSTNAME}')
    print(f'  Lookback    : last {LOOKBACK_MIN} min')
    print(f'  Model       : {cfg.MODEL_PATH.name}')
    print(f'  XGBoost dir : {cfg.XGBOOST_DIR.name}')
    artifacts_preview = load_artifacts(cfg.ARTIFACTS_PATH)
    th = artifacts_preview['thresholds']
    print(f'  Thresholds  : warning={th["warning"]:.4f}  high={th["high"]:.4f}  '
          f'disaster={th["disaster"]:.4f}')

    # ── 1. Fetch live metrics ─────────────────────────────────────
    api = ZabbixAPIClient(cfg.ZABBIX_SERVER_URL, cfg.ZABBIX_API_USER, cfg.ZABBIX_API_PASSWORD)
    api.login()
    try:
        df = api.fetch_latest_metrics(HOSTNAME, ZABBIX_MONITOR_ITEM_KEYS, minutes=LOOKBACK_MIN)
    finally:
        api.logout()

    banner('1. Live auth.fail.count history (Zabbix, 1-min resampled)')
    if 'auth.fail.count' in df.columns:
        afc = (
            df.set_index('ts')[['auth.fail.count']]
            .resample('1min').max()
            .dropna()
            .tail(15)
        )
        for ts, row in afc.iterrows():
            v = float(row['auth.fail.count'])
            bar = '█' * min(60, int(v))
            print(f'  {ts.strftime("%H:%M")}  fails={v:5.0f}  {bar}')
        peak = float(afc['auth.fail.count'].max())
        print(f'\n  → peak in window: {peak:.0f} fails/min')
        if peak >= 20:
            print('  → matches training "big_spike" band (20-80) → expect brute_force class')
    else:
        print('  ⚠ auth.fail.count column missing in fetched data')

    # ── 2. Build sequences and run LSTM ───────────────────────────
    artifacts = artifacts_preview
    scaler = load_scaler(cfg.PIPELINE_PATH)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(artifacts, cfg.MODEL_PATH, device)

    feature_cols = artifacts['feature_cols']
    window_size = artifacts['hyperparameters']['window_size']
    sequences, df_processed = preprocess(df, scaler, feature_cols, window_size)
    if len(sequences) == 0:
        print('\n  ⚠ Not enough samples to build a window. Wait for next scrape and retry.')
        return 1

    preds = predict(model, sequences, device, artifacts['thresholds'])

    # Pick the window whose last timestep saw the largest auth_fail_count
    # — this is the window where the brute-force burst was active.
    if 'auth_fail_count' in df_processed.columns:
        afc_series = df_processed['auth_fail_count'].values
    else:
        afc_series = np.zeros(len(df_processed))
    # Each sequence i covers samples [i, i+window_size); use the max in-window.
    win_afc = np.array([
        afc_series[i:i + window_size].max() if i + window_size <= len(afc_series) else 0
        for i in range(len(sequences))
    ])
    peak_idx = int(win_afc.argmax()) if len(win_afc) else 0
    print(f'\n  [picked window #{peak_idx + 1} of {len(sequences)} — '
          f'peak auth_fail_count in window = {win_afc[peak_idx]:.0f}]')

    banner('2. LSTM Autoencoder — reconstruction error around the attack window')
    print(f'  {"#":>4}  {"win_auth_fails":>14}  {"score":>9}  {"severity":<10}')
    show_lo = max(0, peak_idx - 4)
    show_hi = min(len(preds), peak_idx + 6)
    for i in range(show_lo, show_hi):
        marker = ' ← PEAK' if i == peak_idx else ''
        print(f'  {i + 1:>4}  {win_afc[i]:>14.0f}  '
              f'{preds[i]["anomaly_score"]:>9.3f}  {preds[i]["severity"]:<10}{marker}')

    # ── 3. Per-feature attribution on the peak attack window ─────────────────────────────────────────────────────────────────────────────
    banner(f'3. Per-feature error attribution — attack window #{peak_idx + 1}')
    attribution = compute_feature_attribution(
        model, sequences[peak_idx], device, feature_cols, top_k=5
    )
    print(f'  {"feature":<28} {"sq.error":>12}  {"share":>8}')
    for a in attribution:
        bar = '█' * int(a['share'] * 40)
        print(f'  {a["feature"]:<28} {a["error"]:>12.4f}  {a["share"] * 100:>6.1f}%  {bar}')

    auth_share = next(
        (a['share'] for a in attribution if a['feature'] == 'auth_fail_count'),
        0.0,
    )
    if auth_share > 0:
        print(f'\n  → auth_fail_count contributes {auth_share*100:.1f}% of total recon error')
        if auth_share >= 0.20:
            print('  → STRONG brute-force signal — single feature dominates')
    else:
        print('\n  → auth_fail_count not in top-5 (attack signal still being absorbed)')

    # ── 4. XGBoost classification ─────────────────────────────────
    banner('4. XGBoost Stage-2 Classifier — attack type')
    classifier = load_classifier()
    if classifier is None:
        print('  ⚠ XGBoost classifier disabled or missing.')
        return 0

    # Run on the windows around the peak so the trend is visible.
    lo = max(0, peak_idx - 2)
    hi = min(len(sequences), peak_idx + 3)
    classifications = classify_attack(
        classifier, model, sequences[lo:hi], device, feature_cols
    )
    print(f'  {"#":>4}  {"win_fails":>9}  {"attack_type":<22} {"conf":>6}  '
          f'{"gate@" + str(cfg.XGBOOST_MIN_CONFIDENCE):>10}')
    print('  ' + '-' * 64)
    for off, c in enumerate(classifications):
        idx = lo + off
        conf = c.get('confidence', 0.0)
        gated = '✓ pass' if conf >= cfg.XGBOOST_MIN_CONFIDENCE else 'below gate'
        marker = ' ← PEAK' if idx == peak_idx else ''
        print(f'  {idx + 1:>4}  {win_afc[idx]:>9.0f}  '
              f'{c.get("attack_type", "?"):<22} {conf:>6.3f}  {gated:>10}{marker}')

    # Top-3 probability breakdown for the PEAK window.
    peak_class = classifications[peak_idx - lo]
    last_probs = peak_class.get('probabilities', {})
    if last_probs:
        ranked = sorted(last_probs.items(), key=lambda kv: kv[1], reverse=True)[:5]
        print('\n  Top-5 class probabilities for the PEAK attack window:')
        for name, p in ranked:
            bar = '█' * int(p * 40)
            print(f'    {name:<22} {p*100:>5.1f}%  {bar}')
        bf_prob = last_probs.get('brute_force', 0.0)
        bf_rank = next((i + 1 for i, (n, _) in enumerate(
            sorted(last_probs.items(), key=lambda kv: kv[1], reverse=True))
            if n == 'brute_force'), None)
        if bf_rank:
            print(f'\n  brute_force rank: #{bf_rank}/{len(last_probs)}  '
                  f'probability={bf_prob*100:.2f}%')

    banner('Demo Summary')
    pk = preds[peak_idx]
    print(f'  Peak attack window  : #{peak_idx + 1}  '
          f'(auth_fail_count peak = {win_afc[peak_idx]:.0f})')
    print(f'  LSTM raw severity   : {pk["severity"]}  score={pk["anomaly_score"]:.3f}')
    print(f'  XGBoost class       : {peak_class.get("attack_type", "?")} '
          f'(conf={peak_class.get("confidence", 0):.3f})')
    print(f'  Top recon feature   : {attribution[0]["feature"]} '
          f'({attribution[0]["share"]*100:.1f}%)')
    print()
    return 0


if __name__ == '__main__':
    sys.exit(main())
