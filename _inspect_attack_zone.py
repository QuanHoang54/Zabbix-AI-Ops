"""Inspect XGBoost probabilities and gating decisions for the zabbix7
DDoS attack zone (windows 55-78)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.middleware.predictor import (
    classify_attack, load_artifacts, load_classifier,
    load_model, load_scaler, predict, preprocess,
)

ATTACK_FILE = PROJECT_ROOT / "tests" / "sample_data" / "zabbix7_Zabbix server_rawkeys_60s_1d.csv"
ZONE = (50, 80)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts = load_artifacts()
    model = load_model(artifacts, device=device)
    scaler = load_scaler()
    clf = load_classifier()

    feat_cols = artifacts["feature_cols"]
    win = artifacts["hyperparameters"]["window_size"]
    df = pd.read_csv(ATTACK_FILE)

    seqs, df_p = preprocess(df, scaler, feat_cols, win)
    raw_arr = df_p[feat_cols].to_numpy()
    seqs_raw = np.array([raw_arr[i:i + win] for i in range(len(raw_arr) - win + 1)])

    # Indices in raw featurecols
    f_syn = feat_cols.index("tcp_syn_recv")
    f_est = feat_cols.index("tcp_established")
    f_in  = feat_cols.index("net_in_bytes")
    f_out = feat_cols.index("net_out_bytes")
    f_auth = feat_cols.index("auth_fail_count")

    res = classify_attack(clf, model, seqs, device, feat_cols, sequences_raw=seqs_raw)

    print(f"file: {ATTACK_FILE.name}")
    print(f"windows: {len(seqs)}  zone: {ZONE}\n")
    hdr = f"{'win':>4} {'syn':>5} {'est':>5} {'netI':>7} {'netO':>7} {'auth':>5}  " \
          f"{'final':<20} {'rawpred':<20} {'top3 (prob)':<60}"
    print(hdr)
    print("-" * len(hdr))
    for i in range(ZONE[0], min(ZONE[1] + 1, len(seqs))):
        m = seqs_raw[i].max(axis=0)
        r = res[i]
        proba = r["probabilities"]
        top3 = sorted(proba.items(), key=lambda kv: -kv[1])[:3]
        top3_str = "  ".join(f"{k}={v:.3f}" for k, v in top3)
        ddos_p = proba.get("ddos_flood", 0.0)
        rfrom = r.get("rerouted_from") or "-"
        print(f"{i:>4} {int(m[f_syn]):>5} {int(m[f_est]):>5} {int(m[f_in]):>7} "
              f"{int(m[f_out]):>7} {int(m[f_auth]):>5}  "
              f"{r['attack_type']:<20} {r['raw_attack_type']:<20} {top3_str}"
              f"  | ddos_p={ddos_p:.4f}  reroute_from={rfrom}")


if __name__ == "__main__":
    main()
