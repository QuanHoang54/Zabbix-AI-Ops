"""
Demo: Send a test anomaly alert email via the AnomalyEmailNotifier.

Reads SMTP credentials from .env (ALERT_SMTP_USER, ALERT_SMTP_PASSWORD, etc.).
Set ALERT_EMAIL_ENABLED=true in your .env before running.
"""

import sys
import os

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.middleware.email_notifier import AnomalyEmailNotifier

# Uses all ALERT_* settings from .env / config.py
# Override consecutive_hits=1 and cooldown=0 for instant demo
notifier = AnomalyEmailNotifier(
    consecutive_hits=1,        # fire on first hit for demo
    time_window_sec=60,
    email_cooldown_sec=0,      # no cooldown for demo
)

# Simulated anomaly prediction
fake_prediction = {
    "anomaly_score": 0.985432,
    "severity": "Disaster",
    "attack_type": "cpu_spike",
    "attack_confidence": 0.92,
    "probabilities": {
        "cpu_spike": 0.92,
        "memory_leak": 0.05,
        "disk_flood": 0.02,
        "normal": 0.01,
    },
}

print("Sending test anomaly alert email...")
result = notifier.record(fake_prediction, source="demo_test")
print(f"Result: {result}")
