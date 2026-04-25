"""Labeled real-data perf test.

Files in tests/sample_data/ classified as:
  - NORMAL:  zabbix_Ubuntu-quannh_rawkeys_60s_15m*.csv  (4 files)
  - ATTACK:  zabbix6_Zabbix server_rawkeys_60s_1d.csv  (brute_force only)
             zabbix7_Zabbix server_rawkeys_60s_1d.csv  (ddos_flood only)

Per the user's labeling (Apr 2026):
  - zabbix6 is the brute_force capture (auth_fail spike, only 6 rows)
  - zabbix7 is the ddos_flood capture (SYN/ESTABLISHED/net spikes
    at rows 64-87 / timestamps 17:30-17:53). Earlier auth_fail noise
    is NOT brute force — it's pre-attack scanner background.
"""
from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.middleware.predictor import (
    SeveritySmoother, classify_attack, load_artifacts, load_classifier,
    load_model, load_scaler, predict, preprocess,
)

SAMPLE_DIR = PROJECT_ROOT / "tests" / "sample_data"

# attack_window_range: inclusive (start, end) sliding-window indices that
# correspond to the actual attack timeframe; windows outside this range
# are treated as 'pre/post' background and don't penalize correct-class
# scoring. None means the whole file is the attack period (or normal).
LABELED = {
    "zabbix_Ubuntu-quannh_rawkeys_60s_15m.csv":   {"label": "normal", "expected": None,            "attack_window_range": None},
    "zabbix_Ubuntu-quannh_rawkeys_60s_15m-2.csv": {"label": "normal", "expected": None,            "attack_window_range": None},
    "zabbix_Ubuntu-quannh_rawkeys_60s_15m-4.csv": {"label": "normal", "expected": None,            "attack_window_range": None},
    "zabbix_Ubuntu-quannh_rawkeys_60s_15m-6.csv": {"label": "normal", "expected": None,            "attack_window_range": None},
    "zabbix6_Zabbix server_rawkeys_60s_1d.csv":   {"label": "attack", "expected": {"brute_force"}, "attack_window_range": None},
    "zabbix7_Zabbix server_rawkeys_60s_1d.csv":   {"label": "attack", "expected": {"ddos_flood"},  "attack_window_range": (55, 78)},
}


def evaluate(csv_path, model, scaler, classifier, artifacts, device):
    df = pd.read_csv(csv_path)
    feature_cols = artifacts["feature_cols"]
    window_size = artifacts["hyperparameters"]["window_size"]
    thresholds = artifacts["thresholds"]

    sequences, df_proc = preprocess(df, scaler, feature_cols, window_size)
    if len(sequences) == 0:
        return {"error": "not enough rows"}

    # Build raw (un-scaled) windows for baseline-aware gating
    raw_arr = df_proc[feature_cols].to_numpy()
    sequences_raw = np.array([raw_arr[i:i + window_size]
                              for i in range(len(raw_arr) - window_size + 1)])

    raw = predict(model, sequences, device, thresholds)
    smoother = SeveritySmoother(window=3, min_hits=2)
    smoothed = [smoother.smooth(p) for p in raw]
    raw_counts = Counter(p["severity"] for p in raw)
    sm_counts = Counter(p["severity"] for p in smoothed)
    scores = np.array([p["anomaly_score"] for p in raw])

    anom_idx = [i for i, p in enumerate(raw) if p["is_anomaly"]]
    attack_votes = Counter()
    raw_attack_votes = Counter()
    confs = []
    gated_count = 0
    per_window_attack: dict = {}  # win_idx -> (attack_type, confidence)
    if classifier is not None and anom_idx:
        seqs_anom = sequences[anom_idx]
        seqs_raw_anom = sequences_raw[anom_idx]
        atk = classify_attack(classifier, model, seqs_anom, device,
                              feature_cols, sequences_raw=seqs_raw_anom)
        for win_i, r in zip(anom_idx, atk):
            attack_votes[r["attack_type"]] += 1
            raw_attack_votes[r.get("raw_attack_type", r["attack_type"])] += 1
            confs.append(r["confidence"])
            per_window_attack[win_i] = (r["attack_type"], r["confidence"])
            if not r.get("signature_match", True):
                gated_count += 1

    return {
        "n_rows": len(df),
        "n_windows": len(sequences),
        "n_anom": len(anom_idx),
        "score_min": float(scores.min()),
        "score_mean": float(scores.mean()),
        "score_p95": float(np.percentile(scores, 95)),
        "score_max": float(scores.max()),
        "raw_sev": dict(raw_counts),
        "smoothed_sev": dict(sm_counts),
        "attack_votes": dict(attack_votes),
        "raw_attack_votes": dict(raw_attack_votes),
        "gated_count": gated_count,
        "avg_conf": float(np.mean(confs)) if confs else None,
        "per_window_attack": per_window_attack,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts = load_artifacts()
    model = load_model(artifacts, device=device)
    scaler = load_scaler()
    classifier = load_classifier()

    print("=" * 80)
    print("Labeled Real-Data Performance Test")
    print(f"  Thresholds W/H/D : {artifacts['thresholds']['warning']:.4f} / "
          f"{artifacts['thresholds']['high']:.4f} / {artifacts['thresholds']['disaster']:.4f}")
    print(f"  XGB classes      : {len(classifier.attack_types)}")
    print("=" * 80)

    results = {}
    for name, meta in LABELED.items():
        path = SAMPLE_DIR / name
        if not path.exists():
            print(f"\n[MISSING] {name}")
            continue
        print(f"\n[{meta['label'].upper()}] {name}")
        if meta["expected"]:
            print(f"  Expected attacks : {sorted(meta['expected'])}")
        res = evaluate(path, model, scaler, classifier, artifacts, device)
        results[name] = (meta, res)
        if "error" in res:
            print(f"  SKIPPED: {res['error']}")
            continue
        print(f"  rows={res['n_rows']}  windows={res['n_windows']}  anomalous(raw)={res['n_anom']}")
        print(f"  score: min={res['score_min']:.4f}  mean={res['score_mean']:.4f}  "
              f"p95={res['score_p95']:.4f}  max={res['score_max']:.4f}")
        print(f"  raw severity     : {res['raw_sev']}")
        print(f"  smoothed severity: {res['smoothed_sev']}")
        if res["attack_votes"]:
            print(f"  XGBoost votes    : {res['attack_votes']}")
            print(f"  raw votes (pre-gate): {res['raw_attack_votes']}")
            print(f"  gated (signature mismatch): {res['gated_count']}")
            print(f"  avg confidence   : {res['avg_conf']:.3f}")

    # ── Aggregate by label ──────────────────────────────────
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    # Normal files: smoothed FP rate
    norm_total = norm_fp = 0
    for name, (meta, res) in results.items():
        if meta["label"] != "normal" or "error" in res:
            continue
        norm_total += res["n_windows"]
        norm_fp += sum(v for k, v in res["smoothed_sev"].items() if k != "Normal")
    if norm_total:
        print(f"\nNORMAL files (4 captures, idle Ubuntu host):")
        print(f"  total windows         : {norm_total}")
        print(f"  smoothed FP rate      : {norm_fp}/{norm_total} = {100*norm_fp/norm_total:.2f}%")
        print(f"  (target: <10% — these are very short 15-min snippets)")

    # Attack files: detection rate + correct-class rate, restricted to
    # the labeled attack window range (if provided).
    print(f"\nATTACK files (zabbix6=brute_force, zabbix7=ddos_flood):")
    for name, (meta, res) in results.items():
        if meta["label"] != "attack" or "error" in res:
            continue
        det = sum(v for k, v in res["smoothed_sev"].items() if k != "Normal")
        det_rate = 100 * det / res["n_windows"] if res["n_windows"] else 0
        votes = res["attack_votes"]
        expected = meta["expected"]
        rng = meta.get("attack_window_range")

        # Per-window attack: filter to the labeled attack window range
        pwa = res.get("per_window_attack", {})
        if rng is not None:
            lo, hi = rng
            zone = {i: v for i, v in pwa.items() if lo <= i <= hi}
            zone_label = f"windows {lo}-{hi}"
        else:
            zone = pwa
            zone_label = "all windows"

        zone_votes = Counter(t for (t, _c) in zone.values())
        zone_correct = sum(v for k, v in zone_votes.items() if k in expected)
        zone_total = sum(zone_votes.values())
        zone_pct = 100 * zone_correct / zone_total if zone_total else 0

        # Overall (whole-file) correctness for backwards-compat reporting
        correct = sum(v for k, v in votes.items() if k in expected)
        total_votes = sum(votes.values())
        correct_rate = 100 * correct / total_votes if total_votes else 0

        print(f"\n  {name}")
        print(f"    detection rate (smoothed)         : {det}/{res['n_windows']} = {det_rate:.1f}%")
        print(f"    XGBoost votes (whole file)        : {votes}")
        print(f"    correct-class (whole file, in {sorted(expected)}): {correct}/{total_votes} = {correct_rate:.1f}%")
        if rng is not None:
            print(f"    attack zone votes ({zone_label}): {dict(zone_votes)}")
            print(f"    correct-class (attack zone)       : {zone_correct}/{zone_total} = {zone_pct:.1f}%")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
