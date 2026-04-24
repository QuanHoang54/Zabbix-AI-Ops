"""Verify the LSTM autoencoder doesn't false-positive on real normal data.

This is the production check: feed actual real Zabbix CSV data through
the live predictor stack and confirm that the great majority of windows
remain at severity=Normal (anomaly_score below the warning threshold).
"""
import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src'))

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, predict
)
from src.middleware.config import (
    MODEL_PATH, ARTIFACTS_PATH, PIPELINE_PATH, XGBOOST_DIR
)
from src.models.xgboost_classifier import AttackClassifier
from src.pipeline.preprocessing import ZabbixPreprocessingPipeline

print("=" * 70)
print("  Real-CSV false-positive check — production stack on real data")
print("=" * 70)

art = load_artifacts(ARTIFACTS_PATH)
device = torch.device('cpu')
model = load_model(art, MODEL_PATH, device)
clf = AttackClassifier.load(XGBOOST_DIR)
pipeline = ZabbixPreprocessingPipeline.load(PIPELINE_PATH)
print(f"  Thresholds:  {art['thresholds']}")
print(f"  Features:    {len(art['feature_cols'])}")

DATA = Path(PROJECT_ROOT) / 'Users' / 'tonydinh' / 'src' / 'data'
csvs = sorted(DATA.glob('zabbix_*.csv'))
csvs = [c for c in csvs if 'wide' not in c.name][:3]   # take 3 CSVs

for csv in csvs:
    df = pd.read_csv(csv)
    df = pipeline.standardize_columns(df)
    df = pipeline.derive_features(df)
    df = pipeline.handle_missing(df)
    scaled = pipeline.transform(df)
    seqs = pipeline.create_sequences(scaled)
    if len(seqs) == 0:
        continue
    preds = predict(model, seqs, device, art['thresholds'])
    cls = clf.classify(model, seqs, device, art['feature_cols'])

    # Severity distribution
    from collections import Counter
    sev_dist = Counter(p['severity'] for p in preds)
    cls_dist = Counter(c['attack_type'] for c in cls)

    print(f"\n  {csv.name}  ({len(seqs):,} windows)")
    print(f"    severity:  {dict(sev_dist)}")
    print(f"    classify:  {dict(cls_dist.most_common(5))}")
    pct_normal = 100 * sev_dist.get('Normal', 0) / len(preds)
    print(f"    Normal severity rate: {pct_normal:.1f}%  (target >= 90%)")
