"""
Run the current LSTM v2 + XGBoost v2 pipeline against the unlabeled
real-capture sample CSVs in tests/sample_data/ and report what the
models output.

These files are 15-min raw-key collections from Ubuntu-quannh — there
are no ground-truth attack labels, so the script reports:

  * severity distribution per file (Normal / Warning / High / Disaster)
  * raw vs smoothed severity
  * XGBoost attack-type votes only on windows the LSTM flagged anomalous
  * basic anomaly-score stats (min / mean / p95 / max)

Treat these captures as 'expected mostly Normal'. Anything else is
either a real anomaly (host actually misbehaved during capture) or a
model false positive.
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

from src.middleware.predictor import (  # noqa: E402
    SeveritySmoother,
    classify_attack,
    load_artifacts,
    load_classifier,
    load_model,
    load_scaler,
    predict,
    preprocess,
)


SAMPLE_DIR = PROJECT_ROOT / "tests" / "sample_data"

# Optional override: pass paths on the command line, e.g.
#   python test_sample_data_performance.py Users/tonydinh/src/data/normal_workload_collected.csv
# If no args are given, every CSV in SAMPLE_DIR is used.


def evaluate_csv(
    csv_path: Path,
    model,
    scaler,
    classifier,
    artifacts,
    device,
) -> dict:
    df = pd.read_csv(csv_path)
    feature_cols = artifacts["feature_cols"]
    window_size = artifacts["hyperparameters"]["window_size"]
    thresholds = artifacts["thresholds"]

    sequences, _ = preprocess(df, scaler, feature_cols, window_size)
    if len(sequences) == 0:
        return {"file": csv_path.name, "error": "not enough rows for one window"}

    raw_preds = predict(model, sequences, device, thresholds)

    smoother = SeveritySmoother(window=3, min_hits=2)
    smoothed = [smoother.smooth(p) for p in raw_preds]

    raw_counts = Counter(p["severity"] for p in raw_preds)
    smooth_counts = Counter(p["severity"] for p in smoothed)
    scores = np.array([p["anomaly_score"] for p in raw_preds])

    # Stage 2: only run XGBoost on windows the LSTM (raw) flagged anomalous
    anom_idx = [i for i, p in enumerate(raw_preds) if p["is_anomaly"]]
    attack_votes: Counter = Counter()
    confs: list[float] = []
    if classifier is not None and anom_idx:
        seqs_anom = sequences[anom_idx]
        attack_results = classify_attack(
            classifier, model, seqs_anom, device, feature_cols
        )
        for r in attack_results:
            attack_votes[r["attack_type"]] += 1
            confs.append(r["confidence"])

    return {
        "file": csv_path.name,
        "n_rows": len(df),
        "n_windows": len(sequences),
        "score_stats": {
            "min": float(scores.min()),
            "mean": float(scores.mean()),
            "p95": float(np.percentile(scores, 95)),
            "max": float(scores.max()),
        },
        "raw_severity": dict(raw_counts),
        "smoothed_severity": dict(smooth_counts),
        "n_anomalous_windows": len(anom_idx),
        "xgb_attack_votes": dict(attack_votes),
        "xgb_avg_confidence": float(np.mean(confs)) if confs else None,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    artifacts = load_artifacts()
    model = load_model(artifacts, device=device)
    scaler = load_scaler()
    classifier = load_classifier()

    print("=" * 78)
    print("Model under test:")
    print(f"  LSTM v2 features     : {artifacts['hyperparameters']['n_features']}")
    print(f"  Window size          : {artifacts['hyperparameters']['window_size']}")
    print(f"  Thresholds (W/H/D)   : "
          f"{artifacts['thresholds']['warning']:.4f} / "
          f"{artifacts['thresholds']['high']:.4f} / "
          f"{artifacts['thresholds']['disaster']:.4f}")
    print(f"  XGBoost classifier   : "
          f"{'loaded (' + str(len(classifier.attack_types)) + ' classes)' if classifier else 'DISABLED'}")
    print(f"  Device               : {device}")
    print("=" * 78)

    csv_files = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else sorted(SAMPLE_DIR.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files in {SAMPLE_DIR}")
        return

    all_results = []
    for csv_path in csv_files:
        print(f"\n--- {csv_path.name} ---")
        res = evaluate_csv(csv_path, model, scaler, classifier, artifacts, device)
        all_results.append(res)
        if "error" in res:
            print(f"  SKIPPED: {res['error']}")
            continue
        s = res["score_stats"]
        print(f"  rows={res['n_rows']}  windows={res['n_windows']}")
        print(f"  anomaly_score  min={s['min']:.4f}  mean={s['mean']:.4f}  "
              f"p95={s['p95']:.4f}  max={s['max']:.4f}")
        print(f"  raw severity     : {res['raw_severity']}")
        print(f"  smoothed severity: {res['smoothed_severity']}")
        print(f"  anomalous windows: {res['n_anomalous_windows']} / {res['n_windows']}")
        if res["xgb_attack_votes"]:
            print(f"  XGBoost votes    : {res['xgb_attack_votes']}")
            print(f"  avg confidence   : {res['xgb_avg_confidence']:.3f}")

    # ── Aggregate summary ──────────────────────────────────────────
    total_w = sum(r.get("n_windows", 0) for r in all_results)
    agg_raw: Counter = Counter()
    agg_sm: Counter = Counter()
    agg_atk: Counter = Counter()
    for r in all_results:
        if "error" in r:
            continue
        agg_raw.update(r["raw_severity"])
        agg_sm.update(r["smoothed_severity"])
        agg_atk.update(r["xgb_attack_votes"])

    print("\n" + "=" * 78)
    print("AGGREGATE (assumed-normal captures):")
    print(f"  total windows     : {total_w}")
    print(f"  raw severity      : {dict(agg_raw)}")
    print(f"  smoothed severity : {dict(agg_sm)}")
    if agg_atk:
        print(f"  xgb attack votes  : {dict(agg_atk)}")

    # If these are really normal captures, the FPR is the % of windows
    # the smoother still escalated above Normal.
    fp_windows = sum(v for k, v in agg_sm.items() if k != "Normal")
    if total_w:
        print(f"  smoothed false-positive rate (assuming all normal): "
              f"{fp_windows}/{total_w} = {100 * fp_windows / total_w:.1f}%")
    print("=" * 78)


if __name__ == "__main__":
    main()
