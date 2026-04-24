"""
Alert formatting and Zabbix sender integration with cooldown.
"""

import json
import threading
from datetime import datetime
from typing import Dict, Tuple

from src.middleware.config import SEVERITY_MAP, COOLDOWN_SECONDS, TRAPPER_KEYS

# Import the existing zabbix_sender function from project utils
import sys
import os
_SRC_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'Users', 'tonydinh', 'src')
sys.path.insert(0, os.path.abspath(_SRC_DIR))
from utils.zabbix_api import send_to_zabbix_batch


# ── Per-host cooldown state (thread-safe) ────────────────────
# Key: (hostname, severity); Value: last alert datetime
_last_alert: Dict[Tuple[str, str], datetime] = {}
_lock = threading.Lock()


def reset_cooldown():
    """Reset all cooldown timers (useful for testing)."""
    with _lock:
        _last_alert.clear()


def send_alert(
    prediction: Dict,
    source: str,
    hostname: str,
    sender_ip: str,
    sender_port: int,
    dry_run: bool = True,
) -> Dict:
    """
    Format and send an anomaly alert to Zabbix via trapper items.

    Respects cooldown per severity level to avoid flooding.

    Parameters
    ----------
    prediction : dict with anomaly_score, severity, severity_code
    source : str identifying data source (e.g. 'zabbix_api', 'sim:cpu_spike')
    hostname : Zabbix host name
    sender_ip : Zabbix server IP
    sender_port : Zabbix trapper port
    dry_run : If True, log but don't actually send

    Returns
    -------
    dict with success, message
    """
    sev = prediction['severity']
    now = datetime.now()

    # Per-host, per-severity cooldown (thread-safe).
    # Normal heartbeats are always sent so the dashboard stays current;
    # only Warning/High/Disaster pushes are throttled to avoid alert flooding.
    cooldown_key = (hostname, sev)
    if sev != 'Normal':
        with _lock:
            if cooldown_key in _last_alert:
                elapsed = (now - _last_alert[cooldown_key]).total_seconds()
                if elapsed < COOLDOWN_SECONDS:
                    return {
                        'success': False,
                        'message': f'Cooldown active ({hostname}/{sev}, {COOLDOWN_SECONDS - elapsed:.0f}s left)',
                    }
            _last_alert[cooldown_key] = now

    sev_info = SEVERITY_MAP.get(sev, SEVERITY_MAP['Normal'])
    # Use Zabbix-native severity code (0/2/4/5) for trapper item,
    # NOT the predictor's internal code (0/1/2/3).
    # Triggers in Zabbix check: >=5 (Disaster), >=4 (High), >=2 (Warning).
    zabbix_sev_code = sev_info['zabbix_severity']

    details = json.dumps({
        'score': prediction['anomaly_score'],
        'severity': sev,
        'action': sev_info['action'],
        'source': source,
        'attack_type': prediction.get('attack_type', 'unknown'),
        'attack_confidence': prediction.get('attack_confidence', 0.0),
        'probabilities': prediction.get('probabilities', {}),
        'timestamp': now.isoformat(),
    })

    send_data = [
        (TRAPPER_KEYS['anomaly_score'], str(round(prediction['anomaly_score'], 6))),
        (TRAPPER_KEYS['severity'], sev),
        (TRAPPER_KEYS['severity_code'], str(zabbix_sev_code)),
        (TRAPPER_KEYS['details'], details),
        (TRAPPER_KEYS['attack_type'], prediction.get('attack_type', 'unknown')),
        (TRAPPER_KEYS['attack_confidence'], str(round(prediction.get('attack_confidence', 0.0), 4))),
    ]

    return send_to_zabbix_batch(
        hostname=hostname,
        send_data=send_data,
        server_ip=sender_ip,
        port=sender_port,
        dry_run=dry_run,
    )
