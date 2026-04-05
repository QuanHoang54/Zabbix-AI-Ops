"""
Demo: Send a test anomaly alert email via the AnomalyEmailNotifier.

Uses thefox16122002@gmail.com as both sender and recipient.
"""

from src.middleware.email_notifier import AnomalyEmailNotifier

GMAIL_USER = "thefox16122002@gmail.com"
GMAIL_APP_PASSWORD = "tcox auue mles innl"

notifier = AnomalyEmailNotifier(
    smtp_host="smtp.gmail.com",
    smtp_port=587,
    smtp_user=GMAIL_USER,
    smtp_password=GMAIL_APP_PASSWORD,
    sender=GMAIL_USER,
    recipients=[GMAIL_USER],
    min_severity="High",
    consecutive_hits=1,        # fire on first hit for demo
    time_window_sec=60,
    email_cooldown_sec=0,      # no cooldown for demo
    enabled=True,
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
