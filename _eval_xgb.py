#!/usr/bin/env python3
"""Quick XGBoost evaluation on fresh synthetic data."""
import sys, os
os.environ['PYTHONIOENCODING'] = 'utf-8'
sys.path.insert(0, '.')
sys.path.insert(0, 'Users/tonydinh/src')

import numpy as np, torch, pickle, xgboost as xgb
from pathlib import Path
from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import ZabbixPreprocessingPipeline, DEFAULT_FEATURE_COLS
from utils.attack_dataset_seed import generate_attack_dataset, ATTACK_TYPES, FEATURE_COLS
from sklearn.metrics import classification_report, confusion_matrix

N = len(DEFAULT_FEATURE_COLS)
LSTM_DIR = Path('models/finetuned_v2')

# Generate fresh data with different seed
ds = generate_attack_dataset(samples_per_class=500, window_size=10, seed=99)
X = ds['X']; labels = ds['labels']
print(f"Dataset: {X.shape}")

# Load LSTM
model = LSTMAutoencoder(n_features=N, n_timesteps=10, latent_dim=32,
    encoder_units=[64,32], decoder_units=[32,64], dropout_rate=0.2)
model.load_state_dict(torch.load(LSTM_DIR/'lstm_autoencoder_v2.pt', weights_only=True))
model.eval()

# Scale
pipeline = ZabbixPreprocessingPipeline.load(LSTM_DIR/'preprocessing_pipeline_v2.pkl')
X_scaled = (X - pipeline.scaler.mean_) / pipeline.scaler.scale_

# Extract features
X_t = torch.FloatTensor(X_scaled)
all_l, all_r = [], []
with torch.no_grad():
    for i in range(0, len(X_t), 256):
        b = X_t[i:i+256]
        all_l.append(model.encode(b).numpy())
        all_r.append(model(b).numpy())
latent = np.concatenate(all_l); recon = np.concatenate(all_r)
err = ((X_scaled - recon)**2).mean(axis=1)
X_feat = np.concatenate([latent, err, X_scaled.mean(axis=1), X_scaled.std(axis=1), X_scaled.max(axis=1)], axis=1)

# Predict
clf = xgb.XGBClassifier()
clf.load_model('models/xgboost_v2/xgboost_classifier.json')
with open('models/xgboost_v2/xgboost_scaler.pkl','rb') as f:
    sc = pickle.load(f)
X_sc = sc.transform(X_feat)
y_pred = clf.predict(X_sc)
y_proba = clf.predict_proba(X_sc)

print("\nClassification report (seed=99, 5000 samples):")
print(classification_report(labels, y_pred, target_names=ATTACK_TYPES, digits=4))

cm = confusion_matrix(labels, y_pred)
print("Confusion matrix:")
h = f"{'':>16s}"
for a in ATTACK_TYPES: h += f" {a[:7]:>7s}"
print(h)
for i, row in enumerate(cm):
    line = f"  {ATTACK_TYPES[i]:>14s}"
    for v in row: line += f" {v:>7d}"
    print(line)

# Low confidence
max_p = y_proba.max(axis=1)
low = np.argsort(max_p)[:20]
print("\n20 lowest confidence predictions:")
for idx in low:
    t = ATTACK_TYPES[labels[idx]]
    p = ATTACK_TYPES[y_pred[idx]]
    ok = "OK" if labels[idx]==y_pred[idx] else "WRONG"
    print(f"  true={t:18s} pred={p:18s} conf={max_p[idx]:.4f} {ok}")
