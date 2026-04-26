"""
Middleware configuration — loads from .env file or environment variables.
"""

import os
from pathlib import Path
from dotenv import load_dotenv


# ── Load .env from project root ────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_env_path = _PROJECT_ROOT / '.env'
if _env_path.exists():
    load_dotenv(_env_path)


# ══════════════════════════════════════════════════════════════════
# Zabbix Connection
# ══════════════════════════════════════════════════════════════════
ZABBIX_SERVER_URL = os.getenv('ZABBIX_SERVER_URL', 'http://192.168.8.147/zabbix')
ZABBIX_API_USER = os.getenv('ZABBIX_API_USER', 'Admin')
ZABBIX_API_PASSWORD = os.getenv('ZABBIX_API_PASSWORD', 'zabbix')
ZABBIX_HOSTNAME = os.getenv('ZABBIX_HOSTNAME', 'Ubuntu-quannh')
ZABBIX_SENDER_IP = os.getenv('ZABBIX_SENDER_IP', '192.168.8.147')
ZABBIX_SENDER_PORT = int(os.getenv('ZABBIX_SENDER_PORT', '10051'))

# ── Multi-client host list ───────────────────────────────────────────
# Comma-separated list of Zabbix hostnames to predict on.
# If empty, falls back to single-host ZABBIX_HOSTNAME.
def _parse_hostnames() -> list:
    raw = os.getenv('ZABBIX_HOSTNAMES', '').strip()
    if raw:
        return [h.strip() for h in raw.split(',') if h.strip()]
    return [ZABBIX_HOSTNAME]

ZABBIX_HOSTNAMES = _parse_hostnames()

# ── Optional friendly display names ──────────────────────────────────
# Map technical Zabbix hostname → human-friendly label used in console
# output, email subjects, and email bodies. The technical hostname is
# still used for Zabbix API queries and zabbix_sender.
# .env format (key=value pairs, comma-separated):
#   HOST_DISPLAY_NAMES=Ubuntu-quannh=DMZ-Web-01,Ubuntu-quannh4=Internal-DB-02
def _parse_display_names() -> dict:
    raw = os.getenv('HOST_DISPLAY_NAMES', '').strip()
    out = {}
    if not raw:
        return out
    for pair in raw.split(','):
        if '=' not in pair:
            continue
        k, v = pair.split('=', 1)
        k, v = k.strip(), v.strip()
        if k and v:
            out[k] = v
    return out

HOST_DISPLAY_NAMES = _parse_display_names()


def display_name(hostname: str) -> str:
    """Return the friendly display label for a hostname (or the hostname itself)."""
    return HOST_DISPLAY_NAMES.get(hostname, hostname)


# ── Optional per-host dashboard names ────────────────────────────
# .env format: DASHBOARD_NAMES=Ubuntu-quannh=ClientServer-Dashboard,...
def _parse_dashboard_names() -> dict:
    raw = os.getenv('DASHBOARD_NAMES', '').strip()
    out = {}
    if not raw:
        return out
    for pair in raw.split(','):
        if '=' not in pair:
            continue
        k, v = pair.split('=', 1)
        k, v = k.strip(), v.strip()
        if k and v:
            out[k] = v
    return out

DASHBOARD_NAMES = _parse_dashboard_names()


def dashboard_name(hostname: str) -> str:
    """Return the configured dashboard name for a host, or the default pattern."""
    if hostname in DASHBOARD_NAMES:
        return DASHBOARD_NAMES[hostname]
    return f"AIOps — {display_name(hostname)}"


# Max parallel host workers (live prediction loop)
_hw = os.getenv('HOST_WORKERS', '').strip()
HOST_WORKERS = int(_hw) if _hw else min(8, max(1, len(ZABBIX_HOSTNAMES)))

# ── Trapper item keys (AI results pushed back to Zabbix) ──────────
TRAPPER_KEYS = {
    'anomaly_score': os.getenv('TRAPPER_KEY_SCORE', 'ai.anomaly.score'),
    'severity': os.getenv('TRAPPER_KEY_SEVERITY', 'ai.anomaly.severity'),
    'severity_code': os.getenv('TRAPPER_KEY_CODE', 'ai.anomaly.severity_code'),
    'details': os.getenv('TRAPPER_KEY_DETAILS', 'ai.anomaly.details'),
    'attack_type': os.getenv('TRAPPER_KEY_ATTACK_TYPE', 'ai.anomaly.attack_type'),
    'attack_confidence': os.getenv('TRAPPER_KEY_ATTACK_CONF', 'ai.anomaly.attack_confidence'),
}


# ══════════════════════════════════════════════════════════════════
# Pipeline Settings
# ══════════════════════════════════════════════════════════════════
FETCH_MINUTES = int(os.getenv('FETCH_MINUTES', '10'))
COOLDOWN_SECONDS = int(os.getenv('COOLDOWN_SECONDS', '60'))
DEFAULT_INTERVAL = int(os.getenv('DEFAULT_INTERVAL', '60'))


# ══════════════════════════════════════════════════════════════════
# Email Alert Settings
# ══════════════════════════════════════════════════════════════════
ALERT_EMAIL_ENABLED = os.getenv('ALERT_EMAIL_ENABLED', 'false').lower() in ('true', '1', 'yes')
ALERT_SMTP_HOST = os.getenv('ALERT_SMTP_HOST', 'smtp.gmail.com')
ALERT_SMTP_PORT = int(os.getenv('ALERT_SMTP_PORT', '587'))
ALERT_SMTP_USER = os.getenv('ALERT_SMTP_USER', '')
ALERT_SMTP_PASSWORD = os.getenv('ALERT_SMTP_PASSWORD', '')
ALERT_SENDER = os.getenv('ALERT_SENDER', ALERT_SMTP_USER)
ALERT_RECIPIENTS = [
    r.strip() for r in os.getenv('ALERT_RECIPIENTS', '').split(',') if r.strip()
]
ALERT_MIN_SEVERITY = os.getenv('ALERT_MIN_SEVERITY', 'High')          # High | Disaster
ALERT_CONSECUTIVE_HITS = int(os.getenv('ALERT_CONSECUTIVE_HITS', '2'))
ALERT_TIME_WINDOW_SEC = int(os.getenv('ALERT_TIME_WINDOW_SEC', '300'))   # 5 minutes
ALERT_EMAIL_COOLDOWN_SEC = int(os.getenv('ALERT_EMAIL_COOLDOWN_SEC', '600'))  # 10 min cooldown

# Periodic report generation interval (seconds). Set 0 to disable.
# When running --live --send, a short report is generated + emailed every N seconds.
REPORT_INTERVAL_SEC = int(os.getenv('REPORT_INTERVAL_SEC', '3600'))  # default 1 hour


# ══════════════════════════════════════════════════════════════════
# Model & Artifact Paths
# ══════════════════════════════════════════════════════════════════
# Defaults point to the v2 model trained with the full 21-feature set
# (11 base + 6 TCP/process/auth for DDoS+brute_force + 4 Apache-log for
# SQL Injection).  Override via .env if you want to fall back to the
# legacy 11-feature notebook-trained models in Users/tonydinh/models/.
_USER_DIR = _PROJECT_ROOT / 'Users' / 'tonydinh'
_V2_FT_DIR = _PROJECT_ROOT / 'models' / 'finetuned_v2'
_V2_XGB_DIR = _PROJECT_ROOT / 'models' / 'xgboost_v2'

MODEL_DIR = Path(os.getenv('MODEL_DIR', str(_V2_FT_DIR)))
MODEL_PATH = MODEL_DIR / os.getenv('MODEL_FILENAME', 'lstm_autoencoder_v2.pt')
ARTIFACTS_PATH = MODEL_DIR / os.getenv('ARTIFACTS_FILENAME', 'calibrated_artifacts_v2.json')
PIPELINE_PATH = Path(os.getenv('PIPELINE_PATH', str(_V2_FT_DIR / 'preprocessing_pipeline_v2.pkl')))

# ── XGBoost Classifier (attack classification — Stage 2) ─────────
XGBOOST_DIR = Path(os.getenv('XGBOOST_DIR', str(_V2_XGB_DIR)))
ENABLE_XGBOOST = os.getenv('ENABLE_XGBOOST', 'true').lower() in ('true', '1', 'yes')
XGBOOST_MIN_CONFIDENCE = float(os.getenv('XGBOOST_MIN_CONFIDENCE', '0.70'))


# ══════════════════════════════════════════════════════════════════
# Severity Classification
# ══════════════════════════════════════════════════════════════════
SEVERITY_MAP = {
    'Normal':   {'zabbix_severity': 0, 'action': 'No action needed'},
    'Warning':  {'zabbix_severity': 2, 'action': 'Monitor closely'},
    'High':     {'zabbix_severity': 4, 'action': 'Immediate investigation required'},
    'Disaster': {'zabbix_severity': 5, 'action': 'Critical — escalate immediately'},
}


def get_config_summary() -> str:
    """Return a formatted summary of current configuration."""
    email_status = 'ON' if ALERT_EMAIL_ENABLED else 'OFF'
    email_info = f" → {len(ALERT_RECIPIENTS)} recipient(s)" if ALERT_EMAIL_ENABLED else ""
    hosts_str = ', '.join(ZABBIX_HOSTNAMES) if len(ZABBIX_HOSTNAMES) <= 4 else \
        f"{', '.join(ZABBIX_HOSTNAMES[:3])}, … (+{len(ZABBIX_HOSTNAMES)-3} more)"
    return (
        f"  Server:    {ZABBIX_SERVER_URL}\n"
        f"  Hosts:     [{len(ZABBIX_HOSTNAMES)}] {hosts_str}\n"
        f"  Sender:    {ZABBIX_SENDER_IP}:{ZABBIX_SENDER_PORT}\n"
        f"  Workers:   {HOST_WORKERS}\n"
        f"  Model:     {MODEL_PATH}\n"
        f"  Pipeline:  {PIPELINE_PATH}\n"
        f"  Artifacts: {ARTIFACTS_PATH}\n"
        f"  XGBoost:   {XGBOOST_DIR} ({'enabled' if ENABLE_XGBOOST else 'disabled'})\n"
        f"  Email:     {email_status}{email_info}\n"
        f"  Fetch:     last {FETCH_MINUTES} min\n"
        f"  Cooldown:  {COOLDOWN_SECONDS}s"
    )
