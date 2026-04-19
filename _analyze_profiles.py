#!/usr/bin/env python3
"""Quick analysis of attack profile separability."""
import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'Users/tonydinh/src')

import numpy as np
from utils.attack_dataset_seed import generate_attack_dataset, ATTACK_TYPES, FEATURE_COLS

ds = generate_attack_dataset(samples_per_class=500, window_size=10, seed=42)
X = ds['X']
labels = ds['labels']

print(f"Shape: {X.shape}")
print()

# Per-class window-level means
header = f"{'Feature':>20s}"
for a in ATTACK_TYPES:
    header += f"  {a[:8]:>8s}"
print("Per-class feature means (window-averaged):")
print(header)

for j, feat in enumerate(FEATURE_COLS):
    row = f"{feat:>20s}"
    for c in range(len(ATTACK_TYPES)):
        mask = labels == c
        val = X[mask, :, j].mean()
        row += f"  {val:8.1f}"
    print(row)

print()

# Now test XGBoost with current model to see confusion matrix
import torch, pickle
from pathlib import Path
from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import DEFAULT_FEATURE_COLS

N_FEATURES = len(DEFAULT_FEATURE_COLS)
LSTM_DIR = Path('models/finetuned_v2')

# Load LSTM
model = LSTMAutoencoder(
    n_features=N_FEATURES, n_timesteps=10, latent_dim=32,
    encoder_units=[64,32], decoder_units=[32,64], dropout_rate=0.2
)
model.load_state_dict(torch.load(LSTM_DIR/'lstm_autoencoder_v2.pt', weights_only=True))
model.eval()

# Load pipeline
from src.pipeline.preprocessing import ZabbixPreprocessingPipeline
pipeline = ZabbixPreprocessingPipeline.load(LSTM_DIR/'preprocessing_pipeline_v2.pkl')
scaler_mean = pipeline.scaler.mean_
scaler_scale = pipeline.scaler.scale_

# Scale and extract features
X_scaled = (X - scaler_mean) / scaler_scale
X_t = torch.FloatTensor(X_scaled)

all_latent = []
all_recon = []
with torch.no_grad():
    for i in range(0, len(X_t), 256):
        batch = X_t[i:i+256]
        all_latent.append(model.encode(batch).numpy())
        all_recon.append(model(batch).numpy())

latent = np.concatenate(all_latent)
recon = np.concatenate(all_recon)
per_feat_err = ((X_scaled - recon) ** 2).mean(axis=1)
win_mean = X_scaled.mean(axis=1)
win_std = X_scaled.std(axis=1)
win_max = X_scaled.max(axis=1)
X_feat = np.concatenate([latent, per_feat_err, win_mean, win_std, win_max], axis=1)
print(f"XGBoost features: {X_feat.shape}")

# Load XGBoost
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

clf = xgb.XGBClassifier()
clf.load_model('models/xgboost_v2/xgboost_classifier.json')
with open('models/xgboost_v2/xgboost_scaler.pkl', 'rb') as f:
    xgb_scaler = pickle.load(f)

X_sc = xgb_scaler.transform(X_feat)
y_pred = clf.predict(X_sc)
y_proba = clf.predict_proba(X_sc)

# Classification report
print("\nClassification report on fresh 5000-sample dataset:")
print(classification_report(labels, y_pred, target_names=ATTACK_TYPES, digits=4))

# Confusion matrix
cm = confusion_matrix(labels, y_pred)
print("Confusion matrix:")
print(f"{'':>16s}", end='')
for a in ATTACK_TYPES:
    print(f" {a[:6]:>6s}", end='')
print()
for i, row in enumerate(cm):
    print(f"  {ATTACK_TYPES[i]:>14s}", end='')
    for v in row:
        print(f" {v:>6d}", end='')
    print()

# Find low-confidence predictions
print("\nLowest confidence predictions:")
max_proba = y_proba.max(axis=1)
low_conf_idx = np.argsort(max_proba)[:20]
for idx in low_conf_idx:
    true_label = ATTACK_TYPES[labels[idx]]
    pred_label = ATTACK_TYPES[y_pred[idx]]
    conf = max_proba[idx]
    correct = "OK" if labels[idx] == y_pred[idx] else "WRONG"
    print(f"  idx={idx:4d}  true={true_label:18s}  pred={pred_label:18s}  conf={conf:.4f}  {correct}")
