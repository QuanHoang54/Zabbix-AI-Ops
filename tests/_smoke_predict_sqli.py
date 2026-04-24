"""End-to-end test: feed a synthetic SQL-injection window through the
production predictor stack and confirm it (a) flags as anomaly and
(b) classifies as `sql_injection`.

Run:
    .\.venv\Scripts\python.exe tests\_smoke_predict_sqli.py
"""
import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src'))

import json
import numpy as np
import torch

from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, predict
)
from src.middleware.config import (
    MODEL_PATH, ARTIFACTS_PATH, PIPELINE_PATH, XGBOOST_DIR
)
from src.models.xgboost_classifier import AttackClassifier
from utils.attack_dataset_seed import (
    generate_attack_windows, ATTACK_TYPES, FEATURE_COLS,
)

print("=" * 70)
print("  End-to-end smoke test — SQL Injection detection")
print("=" * 70)

# ── Load production artifacts ──────────────────────────────────────
art = load_artifacts(ARTIFACTS_PATH)
device = torch.device('cpu')
model = load_model(art, MODEL_PATH, device)
scaler = load_scaler(PIPELINE_PATH)
clf = AttackClassifier.load(XGBOOST_DIR)
print(f"  LSTM features:    {art['hyperparameters']['n_features']}")
print(f"  Feature columns:  {len(art['feature_cols'])}")
print(f"  XGBoost classes:  {clf.attack_types}")
print(f"  Thresholds:       {art['thresholds']}")

# ── Generate fresh test windows for a few attack types ─────────────
results = {}
for attack in ['normal', 'sql_injection', 'ddos_flood', 'brute_force']:
    X, _ = generate_attack_windows(
        attack_type=attack,
        n_windows=20,
        window_size=10,
        intensity='moderate',
        rng=np.random.default_rng(2026),
    )
    # Scale with the production scaler
    X_scaled = scaler.transform(X.reshape(-1, len(FEATURE_COLS))).reshape(X.shape)

    # Anomaly score from LSTM
    preds = predict(model, X_scaled, device, art['thresholds'])
    severity_codes = [p['severity_code'] for p in preds]
    n_flagged = sum(1 for c in severity_codes if c > 0)
    mean_score = float(np.mean([p['anomaly_score'] for p in preds]))

    # Classification from XGBoost
    cls_preds = clf.classify(model, X_scaled, device, list(FEATURE_COLS))
    types = [c['attack_type'] for c in cls_preds]
    confs = [c['confidence'] for c in cls_preds]
    from collections import Counter
    top_class, top_count = Counter(types).most_common(1)[0]

    print(f"\n  attack={attack:<18s}  flagged={n_flagged}/20  mean_score={mean_score:.4f}")
    print(f"    XGBoost majority class: {top_class:<18s} ({top_count}/20, mean conf={np.mean(confs):.3f})")
    results[attack] = (top_class, n_flagged, mean_score)

# ── Assertions ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  Assertions")
print("=" * 70)
ok = True
checks = [
    ('normal',        'normal',        lambda r: r[1] <= 5,  'few false positives (<=5/20)'),
    ('sql_injection', 'sql_injection', lambda r: r[1] >= 15, 'flagged as anomaly (>=15/20)'),
    ('ddos_flood',    'ddos_flood',    lambda r: r[1] >= 15, 'flagged as anomaly'),
    ('brute_force',   'brute_force',   lambda r: r[1] >= 15, 'flagged as anomaly'),
]
for attack, expected_type, anomaly_check, desc in checks:
    r = results[attack]
    cls_ok = (r[0] == expected_type)
    a_ok = anomaly_check(r)
    status = 'PASS' if (cls_ok and a_ok) else 'FAIL'
    if not (cls_ok and a_ok):
        ok = False
    print(f"  [{status}] {attack:<18s}  classified={r[0]:<18s} (expected {expected_type})  "
          f"anomaly: {desc}  → {r[1]}/20 flagged")

print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
