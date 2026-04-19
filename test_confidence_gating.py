"""Quick test of confidence gating across different scenarios."""
from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier, classify_attack,
)
from src.middleware.simulator import simulate_data
from src.middleware.config import XGBOOST_MIN_CONFIDENCE
import torch

# Load
artifacts = load_artifacts()
model = load_model(artifacts)
scaler = load_scaler()
classifier = load_classifier()
device = torch.device('cpu')
thresholds = artifacts['thresholds']
feature_cols = artifacts['feature_cols']
hp = artifacts['hyperparameters']
window_size = hp['window_size']

print(f"XGBOOST_MIN_CONFIDENCE = {XGBOOST_MIN_CONFIDENCE}")
print("=" * 80)

scenarios = ['normal', 'moderate_stress', 'high_stress', 'disaster_mixed',
             'ddos_flood', 'data_exfiltration', 'ransomware',
             'memory_leak', 'fork_bomb', 'disk_failure', 'heavy_transfer']

for sc in scenarios:
    raw_df = simulate_data(20, sc)
    seqs, _ = preprocess(raw_df, scaler, feature_cols, window_size)
    preds = predict(model, seqs, device, thresholds)
    latest = preds[-1]

    if latest['is_anomaly'] and classifier:
        cls = classify_attack(classifier, model, seqs[-1:], device, feature_cols)
        attack = cls[0]['attack_type']
        conf = cls[0]['confidence']
        gated = conf < XGBOOST_MIN_CONFIDENCE
        label = 'uncertain' if gated else attack
        flag = ' ** GATED **' if gated else ''
        print(f"{sc:<25s} | sev={latest['severity']:<10s} | score={latest['anomaly_score']:>8.4f} | "
              f"attack={attack:<20s} conf={conf:.4f} -> {label}{flag}")
    else:
        print(f"{sc:<25s} | sev={latest['severity']:<10s} | score={latest['anomaly_score']:>8.4f} | "
              f"Normal (not anomaly)")
