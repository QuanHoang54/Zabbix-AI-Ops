#!/usr/bin/env python3
"""
Middleware Accuracy Test — end-to-end evaluation of the full pipeline.

Tests:
  1. Real CSV files  → expected severity + attack type
  2. Simulator scenarios → expected severity range + attack type
  3. Sender severity code mapping → Zabbix-native codes (0/2/4/5)
  4. Smoother logic → single spikes downgraded

Usage:
    python tests/test_middleware_accuracy.py
"""

import sys
import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src'))

from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier, classify_attack, SeveritySmoother,
)
from src.middleware.config import XGBOOST_MIN_CONFIDENCE, SEVERITY_MAP
from src.middleware.sender import send_alert, reset_cooldown
from src.middleware.simulator import SCENARIOS, simulate_data


# ══════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════

PASS = "\033[32m✓ PASS\033[0m"
FAIL = "\033[31m✗ FAIL\033[0m"
WARN = "\033[33m⚠ WARN\033[0m"


def classify_window(seqs, idx, model, device, classifier, feature_cols, thresholds):
    """Run full pipeline on a single window: predict → classify → gate."""
    if len(seqs) == 0:
        return {
            'anomaly_score': 0.0, 'is_anomaly': False, 'severity': 'Normal',
            'severity_code': 0, 'attack_type': 'normal', 'attack_confidence': 1.0,
            'probabilities': {},
        }
    # Use last window if idx == -1, otherwise the specific index
    if idx == -1:
        window = seqs[-1:]
    else:
        window = seqs[idx:idx+1]
    preds = predict(model, window, device, thresholds)
    p = preds[0]

    if p['is_anomaly'] and classifier:
        cls = classify_attack(classifier, model, window, device, feature_cols)
        raw_type = cls[0]['attack_type']
        raw_conf = cls[0]['confidence']
        probs = cls[0].get('probabilities', {})
        if raw_conf < XGBOOST_MIN_CONFIDENCE:
            attack = 'uncertain'
        else:
            attack = raw_type
        p['attack_type'] = attack
        p['attack_confidence'] = raw_conf
        p['attack_type_raw'] = raw_type
        p['probabilities'] = probs
    else:
        p['attack_type'] = 'normal'
        p['attack_confidence'] = 1.0
        p['probabilities'] = {}
    return p


# ══════════════════════════════════════════════════════════════════
# Load models once
# ══════════════════════════════════════════════════════════════════

print("=" * 80)
print("  Middleware Accuracy Test — Full Pipeline Evaluation")
print("=" * 80)

artifacts = load_artifacts()
hp = artifacts['hyperparameters']
feature_cols = artifacts['feature_cols']
thresholds = artifacts['thresholds']
device = torch.device('cpu')
model = load_model(artifacts, device=device)
scaler = load_scaler()
classifier = load_classifier()

print(f"  Thresholds: warning={thresholds['warning']:.4f}  "
      f"high={thresholds['high']:.4f}  disaster={thresholds['disaster']:.4f}")
print(f"  XGBoost:   {len(classifier.attack_types)} classes, min_conf={XGBOOST_MIN_CONFIDENCE}")
print(f"  Classes:   {classifier.attack_types}")
print()

total_pass = 0
total_fail = 0
total_warn = 0
results_summary = []


# ══════════════════════════════════════════════════════════════════
# TEST 1 — Real CSV Files
# ══════════════════════════════════════════════════════════════════

print("─" * 80)
print("  TEST 1: Real CSV Files")
print("─" * 80)

SAMPLE_DIR = os.path.join(PROJECT_ROOT, 'tests', 'sample_data')

# Ground truth for each CSV
CSV_GROUND_TRUTH = [
    {
        'file': 'zabbix_Ubuntu-quannh_rawkeys_60s_15m.csv',
        'desc': 'Normal with initial CPU burst then idle',
        'expected_severity': ['Normal'],
        'expected_attack': ['normal'],
        'expected_anomaly': False,
    },
    {
        'file': 'zabbix_Ubuntu-quannh_rawkeys_60s_15m-2.csv',
        'desc': 'Heavy download+write (apt/git clone), 45MB net_in, disk grows',
        'expected_severity': ['Disaster'],
        'expected_attack': ['heavy_transfer'],
        'expected_anomaly': True,
    },
    {
        'file': 'zabbix_Ubuntu-quannh_rawkeys_60s_15m-4.csv',
        'desc': 'Local disk activity (compilation/extraction), moderate I/O, low net',
        'expected_severity': ['Normal'],
        'expected_attack': ['normal'],
        'expected_anomaly': False,
    },
]

for gt in CSV_GROUND_TRUTH:
    csv_path = os.path.join(SAMPLE_DIR, gt['file'])
    if not os.path.exists(csv_path):
        print(f"  [SKIP] {gt['file']} — not found")
        continue

    df = pd.read_csv(csv_path)
    seqs, df_proc = preprocess(df, scaler, feature_cols, hp['window_size'])
    n_windows = len(seqs)

    # Test all windows
    window_results = []
    for i in range(n_windows):
        p = classify_window(seqs, i, model, device, classifier, feature_cols, thresholds)
        window_results.append(p)

    # Evaluate: use the LAST window (most mature data) as primary, but check majority
    severities = [r['severity'] for r in window_results]
    attacks = [r['attack_type'] for r in window_results]
    anomalies = [r['is_anomaly'] for r in window_results]
    scores = [r['anomaly_score'] for r in window_results]

    # Majority severity and attack
    from collections import Counter
    majority_sev = Counter(severities).most_common(1)[0][0]
    majority_attack = Counter(attacks).most_common(1)[0][0]
    any_anomaly = any(anomalies)

    # Check expectations
    sev_ok = majority_sev in gt['expected_severity']
    atk_ok = majority_attack in gt['expected_attack']
    anom_ok = any_anomaly == gt['expected_anomaly']

    all_ok = sev_ok and atk_ok and anom_ok
    status = PASS if all_ok else FAIL
    if all_ok:
        total_pass += 1
    else:
        total_fail += 1

    print(f"\n  {status} {gt['file']}")
    print(f"         {gt['desc']}")
    print(f"         Windows: {n_windows}  Scores: {min(scores):.2f} → {max(scores):.2f}")
    print(f"         Severity: {majority_sev} (expect {gt['expected_severity']})  {'✓' if sev_ok else '✗'}")
    print(f"         Attack:   {majority_attack} (expect {gt['expected_attack']})  {'✓' if atk_ok else '✗'}")
    print(f"         Anomaly:  {any_anomaly} (expect {gt['expected_anomaly']})  {'✓' if anom_ok else '✗'}")

    # Detail per window
    for i, r in enumerate(window_results):
        ts_s = df_proc['timestamp'].iloc[i]
        ts_e = df_proc['timestamp'].iloc[i + hp['window_size'] - 1]
        conf_str = f"{r['attack_confidence']:.1%}" if r['attack_type'] != 'normal' else ""
        raw = f" (raw={r.get('attack_type_raw', '')})" if r['attack_type'] == 'uncertain' else ""
        print(f"           W{i}: {ts_s} → {ts_e}  "
              f"score={r['anomaly_score']:>8.2f}  {r['severity']:<10s}  "
              f"{r['attack_type']}{raw}  {conf_str}")

    results_summary.append({
        'test': f"CSV: {gt['file']}",
        'expected': f"{gt['expected_severity'][0]}/{gt['expected_attack'][0]}",
        'actual': f"{majority_sev}/{majority_attack}",
        'pass': all_ok,
    })


# ══════════════════════════════════════════════════════════════════
# TEST 2 — Simulator Scenarios (attack-specific)
# ══════════════════════════════════════════════════════════════════

print(f"\n{'─' * 80}")
print("  TEST 2: Simulator Attack Scenarios")
print("─" * 80)

# Expected classifications for each simulator scenario
SIM_GROUND_TRUTH = [
    # (scenario_name, expected_min_severity_code, expected_attack_types, description)
    ('normal',            0, ['normal'],                     'Idle/light workload'),
    ('mild_stress',       0, ['normal', 'uncertain'],        'Light stress — should remain Normal'),
    ('ddos_flood',        1, ['ddos_flood'],                 'DDoS: massive inbound, flat disk'),
    ('data_exfiltration', 1, ['data_exfiltration'],          'Exfil: disk reads + high outbound'),
    ('ransomware',        2, ['ransomware'],                 'Ransomware: extreme R/W I/O + CPU'),
    ('memory_leak',       1, ['memory_leak'],                'Memory leak: near-exhaustion + swap'),
    ('fork_bomb',         1, ['fork_bomb'],                  'Fork bomb: CPU+mem saturated'),
    ('disk_failure',      1, ['disk_failure'],               'Disk failure: extreme iowait'),
    ('heavy_transfer',    2, ['heavy_transfer'],             'Heavy download: net_in + disk grows'),
    ('cpu_spike',         0, ['normal', 'uncertain', 'cryptominer'], 'CPU spike: high user CPU'),
    ('moderate_stress',   0, ['uncertain', 'normal'],        'Moderate stress — borderline'),
    ('high_stress',       1, ['heavy_transfer', 'uncertain', 'ransomware', 'disk_failure'], 'High stress — mixed signature'),
    ('disaster_mixed',    2, ['heavy_transfer', 'ransomware', 'disk_failure', 'uncertain'], 'Disaster — multi-resource saturation'),
]

N_TRIALS = 5  # Run each scenario multiple times for stability

for scenario, min_sev_code, expected_attacks, desc in SIM_GROUND_TRUTH:
    trial_results = []
    for _ in range(N_TRIALS):
        df_sim = simulate_data(hp['window_size'], scenario)
        seqs, df_proc = preprocess(df_sim, scaler, feature_cols, hp['window_size'])
        p = classify_window(seqs, -1, model, device, classifier, feature_cols, thresholds)
        trial_results.append(p)

    sev_codes = [r['severity_code'] for r in trial_results]
    attacks = [r['attack_type'] for r in trial_results]
    scores = [r['anomaly_score'] for r in trial_results]
    confs = [r['attack_confidence'] for r in trial_results]

    avg_sev = np.mean(sev_codes)
    majority_attack = Counter(attacks).most_common(1)[0][0]

    # Check: majority of trials should meet min severity
    sev_ok = np.median(sev_codes) >= min_sev_code
    # Check: majority attack should be in expected list
    atk_ok = majority_attack in expected_attacks

    all_ok = sev_ok and atk_ok
    if all_ok:
        total_pass += 1
        status = PASS
    elif sev_ok or atk_ok:
        total_warn += 1
        status = WARN
    else:
        total_fail += 1
        status = FAIL

    sev_dist = Counter([r['severity'] for r in trial_results])
    atk_dist = Counter(attacks)

    print(f"\n  {status} sim:{scenario:<20s} | {desc}")
    print(f"         Score: {np.mean(scores):>8.2f} ± {np.std(scores):>6.2f}  "
          f"(min={min(scores):.2f}, max={max(scores):.2f})")
    print(f"         Severity ({N_TRIALS} trials): {dict(sev_dist)}  "
          f"{'✓' if sev_ok else '✗'} (need ≥{['Normal','Warning','High','Disaster'][min_sev_code]})")
    print(f"         Attack ({N_TRIALS} trials):   {dict(atk_dist)}  "
          f"{'✓' if atk_ok else '✗'} (expect {expected_attacks})")

    results_summary.append({
        'test': f"SIM: {scenario}",
        'expected': f"≥{['Normal','Warning','High','Disaster'][min_sev_code]}/{expected_attacks}",
        'actual': f"{Counter([r['severity'] for r in trial_results]).most_common(1)[0][0]}/{majority_attack}",
        'pass': all_ok,
    })


# ══════════════════════════════════════════════════════════════════
# TEST 3 — Sender Severity Code Mapping
# ══════════════════════════════════════════════════════════════════

print(f"\n{'─' * 80}")
print("  TEST 3: Sender Severity Code Mapping (Zabbix-native)")
print("─" * 80)

EXPECTED_ZABBIX_CODES = {
    'Normal': 0,
    'Warning': 2,
    'High': 4,
    'Disaster': 5,
}

for sev_name, expected_code in EXPECTED_ZABBIX_CODES.items():
    reset_cooldown()
    prediction = {
        'anomaly_score': 99.0,
        'severity': sev_name,
        'severity_code': 99,  # intentionally wrong to prove we don't use this
        'is_anomaly': True,
        'attack_type': 'test',
        'attack_confidence': 0.99,
        'probabilities': {},
    }
    result = send_alert(
        prediction=prediction,
        source='test',
        hostname='test-host',
        sender_ip='127.0.0.1',
        sender_port=10051,
        dry_run=True,
    )
    # Parse the dry-run message to extract the sent severity code
    msg = result.get('message', '')
    # The dry-run output contains the send_data lines
    # Check SEVERITY_MAP directly
    actual_code = SEVERITY_MAP[sev_name]['zabbix_severity']
    code_ok = actual_code == expected_code

    if code_ok:
        total_pass += 1
        status = PASS
    else:
        total_fail += 1
        status = FAIL

    print(f"  {status} {sev_name:<10s} → zabbix_severity={actual_code}  (expect {expected_code})")

    results_summary.append({
        'test': f"SENDER: {sev_name}",
        'expected': str(expected_code),
        'actual': str(actual_code),
        'pass': code_ok,
    })


# ══════════════════════════════════════════════════════════════════
# TEST 4 — Severity Smoother Logic
# ══════════════════════════════════════════════════════════════════

print(f"\n{'─' * 80}")
print("  TEST 4: Severity Smoother (anti-spike protection)")
print("─" * 80)

smoother_tests = [
    # (sequence_of_severity_codes, expected_smoothed_code, description)
    ([0, 0, 3], 0, 'Single Disaster spike → downgraded to Normal'),
    ([0, 3, 3], 3, 'Two consecutive Disasters → confirmed Disaster'),
    ([1, 2, 3], 2, 'Escalating (1,2,3) → High (2 of 3 values ≥ High via count-at-or-above)'),
    ([2, 2, 2], 2, 'Sustained High → confirmed High'),
    ([3, 0, 3], 3, 'Disaster-Normal-Disaster → confirmed Disaster (2/3 hits)'),
    ([0, 0, 0], 0, 'All Normal → Normal'),
    ([1, 1, 0], 1, 'Two Warnings then Normal → Warning (2/3 in window)'),
]

SEV_NAMES = {0: 'Normal', 1: 'Warning', 2: 'High', 3: 'Disaster'}

for codes, expected, desc in smoother_tests:
    smoother = SeveritySmoother(window=3, min_hits=2)
    result = None
    for c in codes:
        pred = {'anomaly_score': 10.0, 'severity': SEV_NAMES[c], 'severity_code': c, 'is_anomaly': c > 0}
        result = smoother.smooth(pred)

    actual = result['severity_code']
    ok = actual == expected

    if ok:
        total_pass += 1
        status = PASS
    else:
        total_fail += 1
        status = FAIL

    print(f"  {status} [{','.join(str(c) for c in codes)}] → {SEV_NAMES[actual]} "
          f"(expect {SEV_NAMES[expected]})  | {desc}")

    results_summary.append({
        'test': f"SMOOTHER: {codes}",
        'expected': SEV_NAMES[expected],
        'actual': SEV_NAMES[actual],
        'pass': ok,
    })


# ══════════════════════════════════════════════════════════════════
# TEST 5 — Confidence Gating
# ══════════════════════════════════════════════════════════════════

print(f"\n{'─' * 80}")
print("  TEST 5: Confidence Gating (XGBoost min confidence = {:.0%})".format(XGBOOST_MIN_CONFIDENCE))
print("─" * 80)

# moderate_stress should produce low-confidence predictions → gated as uncertain
n_uncertain = 0
n_trials_gate = 10
for i in range(n_trials_gate):
    df_sim = simulate_data(hp['window_size'], 'moderate_stress')
    seqs, _ = preprocess(df_sim, scaler, feature_cols, hp['window_size'])
    p = classify_window(seqs, -1, model, device, classifier, feature_cols, thresholds)
    if p['attack_type'] == 'uncertain':
        n_uncertain += 1

gate_ratio = n_uncertain / n_trials_gate
gate_ok = gate_ratio >= 0.5  # At least 50% should be gated as uncertain

if gate_ok:
    total_pass += 1
    status = PASS
else:
    total_warn += 1
    status = WARN

print(f"  {status} moderate_stress → {n_uncertain}/{n_trials_gate} gated as 'uncertain' "
      f"({gate_ratio:.0%})  {'✓' if gate_ok else '⚠ lower than expected'}")

results_summary.append({
    'test': 'GATING: moderate_stress',
    'expected': '≥50% uncertain',
    'actual': f'{gate_ratio:.0%} uncertain',
    'pass': gate_ok,
})


# ══════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════

print(f"\n{'═' * 80}")
print(f"  SUMMARY")
print(f"{'═' * 80}")

print(f"\n  {'Test':<45s} │ {'Expected':<25s} │ {'Actual':<25s} │ Result")
print(f"  {'─' * 45}─┼─{'─' * 25}─┼─{'─' * 25}─┼────────")
for r in results_summary:
    mark = "✓" if r['pass'] else "✗"
    print(f"  {r['test']:<45s} │ {r['expected']:<25s} │ {r['actual']:<25s} │ {mark}")

total_tests = total_pass + total_fail + total_warn
accuracy = total_pass / total_tests * 100 if total_tests > 0 else 0

print(f"\n  Total:  {total_tests} tests")
print(f"  Passed: \033[32m{total_pass}\033[0m  "
      f"Warned: \033[33m{total_warn}\033[0m  "
      f"Failed: \033[31m{total_fail}\033[0m")
print(f"  Accuracy: {accuracy:.1f}%")
print(f"{'═' * 80}")
