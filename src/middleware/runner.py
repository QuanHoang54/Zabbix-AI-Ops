"""
Main runner — orchestrates the real-time fetch → preprocess → predict → send loop.
"""

import sys
import os
import time
import logging
from datetime import datetime

import torch

from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAME, ZABBIX_SENDER_IP, ZABBIX_SENDER_PORT,
    FETCH_MINUTES, get_config_summary,
)
from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
)
from src.middleware.sender import send_alert
from src.middleware.simulator import SCENARIOS, simulate_data

# Import Zabbix API client from project utils
_SRC_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'Users', 'tonydinh', 'src')
sys.path.insert(0, os.path.abspath(_SRC_DIR))
from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS

logger = logging.getLogger(__name__)

# ANSI color codes for terminal output
_SEV_COLORS = {'Normal': '32', 'Warning': '33', 'High': '31', 'Disaster': '35'}


def run_loop(
    interval: int = 60,
    max_iter: int = None,
    live: bool = False,
    send: bool = False,
):
    """
    Run the real-time anomaly detection loop.

    Parameters
    ----------
    interval : int
        Seconds between iterations
    max_iter : int or None
        Stop after N iterations (None = infinite)
    live : bool
        If True, fetch from real Zabbix API; otherwise use simulation
    send : bool
        If True, actually send via zabbix_sender; otherwise dry-run
    """
    dry_run = not send
    scenario_cycle = list(SCENARIOS.keys())

    # ── Banner ────────────────────────────────────────────────────
    print("=" * 70)
    print("  ZabbixAIOps Middleware — Real-Time Anomaly Detection")
    print("=" * 70)
    print(f"  Mode:      {'LIVE (Zabbix API)' if live else 'SIMULATED'}")
    print(f"  Sender:    {'REAL (zabbix_sender)' if send else 'DRY RUN'}")
    print(f"  Interval:  {interval}s")
    print(f"  Max iter:  {max_iter or 'infinite'}")
    print()

    # ── Load artifacts, model, scaler ─────────────────────────────
    artifacts = load_artifacts()
    hp = artifacts['hyperparameters']
    feature_cols = artifacts['feature_cols']
    thresholds = artifacts['thresholds']

    print(f"  Thresholds: warning={thresholds['warning']:.4f}  "
          f"high={thresholds['high']:.4f}  disaster={thresholds['disaster']:.4f}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(artifacts, device=device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model:     loaded ({total_params:,} params, device={device})")

    scaler = load_scaler()
    print(f"  Pipeline:  scaler loaded")

    # ── Zabbix API client (only if --live) ────────────────────────
    zapi = None
    if live:
        try:
            zapi = ZabbixAPIClient(
                ZABBIX_SERVER_URL,
                ZABBIX_API_USER,
                ZABBIX_API_PASSWORD,
            )
            zapi.login()
            print(f"  Zabbix:    connected to {ZABBIX_SERVER_URL}")
        except Exception as e:
            print(f"  [WARN] Zabbix API failed: {e}")
            print(f"         Falling back to simulation mode")
            live = False

    print(f"\n{'=' * 70}")
    print(f"  Starting loop — press Ctrl+C to stop")
    print(f"{'=' * 70}\n")

    iteration = 0
    try:
        while True:
            iteration += 1
            if max_iter and iteration > max_iter:
                break

            t_start = time.time()
            scenario = scenario_cycle[(iteration - 1) % len(scenario_cycle)]
            ts = datetime.now().strftime('%H:%M:%S')

            print(f"[{ts}] -- Iter {iteration} ", end="")

            # ── FETCH ─────────────────────────────────────────────
            if live and zapi:
                try:
                    df = zapi.fetch_latest_metrics(
                        ZABBIX_HOSTNAME,
                        ZABBIX_MONITOR_ITEM_KEYS,
                        minutes=FETCH_MINUTES,
                    )
                    source = 'zabbix_api'
                except Exception as e:
                    print(f"API error: {e} — using simulation")
                    df = simulate_data(hp['window_size'], scenario)
                    source = f'sim:{scenario}'
            else:
                df = simulate_data(hp['window_size'], scenario)
                source = f'sim:{scenario}'

            # ── PREPROCESS ────────────────────────────────────────
            seqs, _ = preprocess(df, scaler, feature_cols, hp['window_size'])

            # ── PREDICT ───────────────────────────────────────────
            preds = predict(model, seqs, device, thresholds)
            latest = preds[-1]

            # ── Color-coded severity output ───────────────────────
            sev = latest['severity']
            score = latest['anomaly_score']
            c = _SEV_COLORS.get(sev, '0')
            print(f"| {source:<20s} | score={score:>10.6f} | "
                  f"\033[{c}m{sev:<10s}\033[0m | ", end="")

            # ── SEND ──────────────────────────────────────────────
            if latest['is_anomaly']:
                result = send_alert(
                    prediction=latest,
                    source=source,
                    hostname=ZABBIX_HOSTNAME,
                    sender_ip=ZABBIX_SENDER_IP,
                    sender_port=ZABBIX_SENDER_PORT,
                    dry_run=dry_run,
                )
                print(f"-> {result['message']}")
            else:
                print(f"-> OK (no alert)")

            # ── WAIT ──────────────────────────────────────────────
            elapsed = time.time() - t_start
            wait = max(0, interval - elapsed)
            if max_iter and iteration >= max_iter:
                break
            if wait > 0:
                time.sleep(wait)

    except KeyboardInterrupt:
        print(f"\n\nStopped after {iteration} iterations")
    finally:
        if zapi:
            zapi.logout()
            print("Zabbix session closed")

    print(f"\n{'=' * 70}")
    print(f"  Done — {iteration} iterations completed")
    print(f"{'=' * 70}")
