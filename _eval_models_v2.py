"""Quick perf check for current LSTM v2 + XGBoost v2 on synthetic attack data.

Uses the production predictor module (same code path as the live middleware).
Generates fresh synthetic attacks (different seed than training) and reports:
  - LSTM binary anomaly detection (attack vs normal)
  - LSTM severity distribution per attack class
  - XGBoost multi-class accuracy + per-class F1
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Users" / "tonydinh" / "src"))

from src.middleware.predictor import (  # noqa: E402
    classify_attack,
    load_artifacts,
    load_classifier,
    load_model,
    load_scaler,
    predict,
)
from utils.attack_dataset_seed import (  # noqa: E402
    ATTACK_TYPES,
    generate_attack_dataset,
)

SAMPLES_PER_CLASS = 200
SEED = 4242


def main() -> int:
    print("=" * 78)
    print("  ZabbixAIOps — Current Model Performance (LSTM v2 + XGBoost v2)")
    print("=" * 78)

    artifacts = load_artifacts()
    feature_cols = artifacts["feature_cols"]
    window_size = artifacts["hyperparameters"]["window_size"]
    thresholds = artifacts["thresholds"]
    n_features = artifacts["hyperparameters"]["n_features"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(artifacts, device=device)
    scaler = load_scaler()
    classifier = load_classifier()

    print(f"  features={n_features}  window={window_size}  device={device}")
    print(f"  thresholds W/H/D = {thresholds['warning']:.3f} / "
          f"{thresholds['high']:.3f} / {thresholds['disaster']:.3f}")
    print(f"  XGB classes ({len(classifier.attack_types)}): {classifier.attack_types}")

    # ── Generate fresh synthetic data (held-out seed) ──────────────────
    print(f"\n  Generating {SAMPLES_PER_CLASS} samples/class (seed={SEED}) ...")
    ds = generate_attack_dataset(
        samples_per_class=SAMPLES_PER_CLASS,
        window_size=window_size,
        seed=SEED,
    )
    X = ds["X"]            # (N, window, n_features) — RAW
    y = ds["labels"]
    names = list(ATTACK_TYPES)
    print(f"  dataset: X={X.shape}  classes={len(names)}: {names}")

    # ── Scale through production scaler ────────────────────────────────
    flat = X.reshape(-1, X.shape[-1])
    flat_s = scaler.transform(flat)
    X_scaled = flat_s.reshape(X.shape).astype(np.float32)

    # ── Stage 1: LSTM anomaly detection ────────────────────────────────
    preds = predict(model, X_scaled, device, thresholds)
    sev = np.array([p["severity"] for p in preds])
    is_anom = np.array([p["is_anomaly"] for p in preds])
    scores = np.array([p["anomaly_score"] for p in preds])

    normal_idx = np.array([i for i, n in enumerate(names) if n == "normal"])
    is_attack_true = ~np.isin(y, normal_idx)

    tp = int(((is_attack_true) & (is_anom)).sum())
    fn = int(((is_attack_true) & (~is_anom)).sum())
    fp = int(((~is_attack_true) & (is_anom)).sum())
    tn = int(((~is_attack_true) & (~is_anom)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(y)

    print("\n" + "─" * 78)
    print("  Stage 1: LSTM Anomaly Detection (binary)")
    print("─" * 78)
    print(f"  TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    print(f"  accuracy={acc:.4f}  precision={prec:.4f}  recall={rec:.4f}  f1={f1:.4f}")
    print(f"  scores: min={scores.min():.3f}  mean={scores.mean():.3f}  "
          f"p95={np.percentile(scores, 95):.3f}  max={scores.max():.3f}")

    print("\n  Severity distribution per class:")
    print(f"  {'class':<22s} {'Normal':>7s} {'Warning':>8s} {'High':>6s} {'Disaster':>9s}")
    for ci, cname in enumerate(names):
        mask = y == ci
        c = Counter(sev[mask])
        print(f"  {cname:<22s} {c.get('Normal',0):>7d} {c.get('Warning',0):>8d} "
              f"{c.get('High',0):>6d} {c.get('Disaster',0):>9d}")

    # ── Stage 2: XGBoost classification ────────────────────────────────
    print("\n" + "─" * 78)
    print("  Stage 2: XGBoost Attack Classification (all windows)")
    print("─" * 78)
    results = classify_attack(classifier, model, X_scaled, device, feature_cols)
    pred_names = [r["attack_type"] for r in results]
    confs = np.array([r["confidence"] for r in results])

    # Map predictions → class index in `names` order
    name_to_idx = {n: i for i, n in enumerate(names)}
    # XGB may include extra classes not in `names` (e.g. its own "normal")
    # Filter to common label set:
    xgb_only = set(classifier.attack_types) - set(names)
    if xgb_only:
        print(f"  (note) XGB-only classes not in synth set: {sorted(xgb_only)}")

    y_pred = np.array(
        [name_to_idx.get(n, -1) for n in pred_names], dtype=int
    )
    valid = y_pred >= 0
    if not valid.all():
        print(f"  dropping {int((~valid).sum())} preds whose class isn't in synth set")
    y_true_v = y[valid]
    y_pred_v = y_pred[valid]

    target_names = names
    report = classification_report(
        y_true_v, y_pred_v,
        labels=list(range(len(target_names))),
        target_names=target_names,
        digits=4, zero_division=0,
    )
    print(report)
    print(f"  mean confidence: {confs.mean():.4f}  "
          f"min={confs.min():.4f}  p05={np.percentile(confs,5):.4f}")

    cm = confusion_matrix(y_true_v, y_pred_v, labels=list(range(len(target_names))))
    print("\n  Confusion matrix (rows=true, cols=pred):")
    head = f"  {'':>20s}"
    for n in target_names:
        head += f" {n[:8]:>8s}"
    print(head)
    for i, row in enumerate(cm):
        line = f"  {target_names[i]:>20s}"
        for v in row:
            line += f" {v:>8d}"
        print(line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
