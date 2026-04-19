"""Train CIC-IDS2017 flow classifier — Track A experimental.

Usage:
    python experimental/cic_ids/train_cic.py
    python experimental/cic_ids/train_cic.py --benign-ratio 3 --seed 7
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data_loader import GROUPED_CLASSES, load_prepared

OUT_DIR = HERE / 'models'


def main():
    p = argparse.ArgumentParser(description="Train CIC-IDS2017 7-class flow classifier")
    p.add_argument('--benign-ratio', type=float, default=3.0,
                   help="Benign:largest-attack ratio after undersampling (default 3)")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n-estimators', type=int, default=300)
    p.add_argument('--max-depth', type=int, default=6)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--early-stop', type=int, default=20)
    p.add_argument('--verbose-eval', type=int, default=25)
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 65)
    print("  CIC-IDS2017 Flow Classifier — Track A (Experimental)")
    print("=" * 65)

    # ── Load data ────────────────────────────────────────────────────
    print("\n[1/5] Loading + preparing CIC-IDS2017...")
    t0 = time.time()
    X_df, y_series, feature_names = load_prepared(
        benign_ratio=args.benign_ratio, seed=args.seed,
    )
    print(f"  Took {time.time() - t0:.1f}s — final shape: {X_df.shape}")

    # ── Label encode ─────────────────────────────────────────────────
    le = LabelEncoder()
    le.fit(GROUPED_CLASSES)
    y = le.transform(y_series.values)
    class_names = list(le.classes_)
    n_classes = len(class_names)
    print(f"  Classes ({n_classes}): {class_names}")

    # ── Split 70/15/15 stratified ────────────────────────────────────
    X_arr = X_df.values.astype(np.float32)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_arr, y, test_size=0.15, random_state=args.seed, stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.176, random_state=args.seed, stratify=y_trainval,
    )
    print(f"\n[2/5] Split: train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}")

    # ── Scale ────────────────────────────────────────────────────────
    print("\n[3/5] Scaling features (StandardScaler)...")
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    # ── Class weights (per sample) ───────────────────────────────────
    sample_weight = compute_sample_weight(class_weight='balanced', y=y_train)
    print(f"  Sample weights computed (balanced): "
          f"min={sample_weight.min():.3f}  max={sample_weight.max():.3f}")

    # ── Train XGBoost ────────────────────────────────────────────────
    print(f"\n[4/5] Training XGBoost "
          f"(n_estimators={args.n_estimators}, max_depth={args.max_depth}, "
          f"lr={args.lr}, early_stop={args.early_stop})...")
    clf = xgb.XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        gamma=0.05,
        reg_alpha=0.05,
        reg_lambda=1.0,
        objective='multi:softprob',
        num_class=n_classes,
        eval_metric='mlogloss',
        early_stopping_rounds=args.early_stop,
        random_state=args.seed,
        n_jobs=-1,
        tree_method='hist',
    )
    t0 = time.time()
    clf.fit(
        X_train_sc, y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val_sc, y_val)],
        verbose=args.verbose_eval,
    )
    train_time = time.time() - t0
    best_iter = int(clf.best_iteration)
    print(f"  Trained in {train_time:.1f}s — best iteration: {best_iter}")

    # ── Evaluate ─────────────────────────────────────────────────────
    print("\n[5/5] Evaluating on held-out test set...")
    y_pred = clf.predict(X_test_sc)
    y_proba = clf.predict_proba(X_test_sc)
    accuracy = accuracy_score(y_test, y_pred)
    mean_conf = float(y_proba.max(axis=1).mean())
    min_conf = float(y_proba.max(axis=1).min())

    print(f"\n  Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Confidence    : mean={mean_conf:.4f}  min={min_conf:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(
        y_test, y_pred, target_names=class_names, digits=4, zero_division=0,
    ))

    cm = confusion_matrix(y_test, y_pred, labels=range(n_classes))
    print("  Confusion Matrix:")
    print(f"  {'':>12s}" + "".join(f" {c[:9]:>9s}" for c in class_names))
    for i, row in enumerate(cm):
        print(f"  {class_names[i]:>12s}" + "".join(f" {v:>9d}" for v in row))

    # Per-class support in test set
    print("\n  Per-class test support:")
    unique, counts = np.unique(y_test, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"    {class_names[u]:>12s}: {c:>7,d}")

    # Top features
    importances = clf.feature_importances_
    top_k = 20
    top_idx = np.argsort(importances)[-top_k:][::-1]
    print(f"\n  Top {top_k} features:")
    for idx in top_idx:
        print(f"    {feature_names[idx]:>30s}: {importances[idx]:.4f}")

    # ── Save artifacts ───────────────────────────────────────────────
    clf.save_model(str(OUT_DIR / 'cic_xgboost.json'))
    with open(OUT_DIR / 'cic_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open(OUT_DIR / 'cic_label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)

    artifacts = {
        'task': 'cic_ids2017_7class_flow_classification',
        'classes': class_names,
        'n_features': len(feature_names),
        'feature_names': feature_names,
        'benign_ratio': args.benign_ratio,
        'seed': args.seed,
        'best_iteration': best_iter,
        'training_time_sec': round(train_time, 1),
        'test_accuracy': accuracy,
        'test_mean_confidence': mean_conf,
        'test_min_confidence': min_conf,
        'classification_report': classification_report(
            y_test, y_pred, target_names=class_names, digits=4,
            zero_division=0, output_dict=True,
        ),
        'confusion_matrix': cm.tolist(),
        'top_20_features': [
            {'name': feature_names[i], 'importance': float(importances[i])}
            for i in top_idx
        ],
    }
    with open(OUT_DIR / 'cic_artifacts.json', 'w') as f:
        json.dump(artifacts, f, indent=2)

    print(f"\n  Saved to: {OUT_DIR}")
    print("=" * 65)


if __name__ == '__main__':
    main()
