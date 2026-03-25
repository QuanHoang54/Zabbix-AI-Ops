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
ZABBIX_SERVER_URL = os.getenv('ZABBIX_SERVER_URL', 'http://192.168.8.147')
ZABBIX_API_USER = os.getenv('ZABBIX_API_USER', 'Admin')
ZABBIX_API_PASSWORD = os.getenv('ZABBIX_API_PASSWORD', 'zabbix')
ZABBIX_HOSTNAME = os.getenv('ZABBIX_HOSTNAME', 'Ubuntu-quannh')
ZABBIX_SENDER_IP = os.getenv('ZABBIX_SENDER_IP', '192.168.8.147')
ZABBIX_SENDER_PORT = int(os.getenv('ZABBIX_SENDER_PORT', '10051'))

# ── Trapper item keys (AI results pushed back to Zabbix) ──────────
TRAPPER_KEYS = {
    'anomaly_score': os.getenv('TRAPPER_KEY_SCORE', 'ai.anomaly.score'),
    'severity': os.getenv('TRAPPER_KEY_SEVERITY', 'ai.anomaly.severity'),
    'severity_code': os.getenv('TRAPPER_KEY_CODE', 'ai.anomaly.severity_code'),
    'details': os.getenv('TRAPPER_KEY_DETAILS', 'ai.anomaly.details'),
}


# ══════════════════════════════════════════════════════════════════
# Pipeline Settings
# ══════════════════════════════════════════════════════════════════
FETCH_MINUTES = int(os.getenv('FETCH_MINUTES', '10'))
COOLDOWN_SECONDS = int(os.getenv('COOLDOWN_SECONDS', '60'))
DEFAULT_INTERVAL = int(os.getenv('DEFAULT_INTERVAL', '60'))


# ══════════════════════════════════════════════════════════════════
# Model & Artifact Paths
# ══════════════════════════════════════════════════════════════════
_USER_DIR = _PROJECT_ROOT / 'Users' / 'tonydinh'
MODEL_DIR = Path(os.getenv('MODEL_DIR', str(_USER_DIR / 'models')))
MODEL_PATH = MODEL_DIR / os.getenv('MODEL_FILENAME', 'lstm_autoencoder_best.pt')
ARTIFACTS_PATH = MODEL_DIR / os.getenv('ARTIFACTS_FILENAME', 'training_artifacts.json')
PIPELINE_PATH = Path(os.getenv('PIPELINE_PATH', str(_USER_DIR / 'src' / 'zabbix_preprocessing_pipeline.pkl')))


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
    return (
        f"  Server:    {ZABBIX_SERVER_URL}\n"
        f"  Hostname:  {ZABBIX_HOSTNAME}\n"
        f"  Sender:    {ZABBIX_SENDER_IP}:{ZABBIX_SENDER_PORT}\n"
        f"  Model:     {MODEL_PATH}\n"
        f"  Pipeline:  {PIPELINE_PATH}\n"
        f"  Artifacts: {ARTIFACTS_PATH}\n"
        f"  Fetch:     last {FETCH_MINUTES} min\n"
        f"  Cooldown:  {COOLDOWN_SECONDS}s"
    )
