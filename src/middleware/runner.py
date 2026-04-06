"""
Main runner — orchestrates the real-time fetch → preprocess → predict → send loop.
"""

import sys
import os
import time
import logging
from datetime import datetime

import pandas as pd
import torch

from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAME, ZABBIX_SENDER_IP, ZABBIX_SENDER_PORT,
    FETCH_MINUTES, get_config_summary,
)
from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier, classify_attack, SeveritySmoother,
)
from src.middleware.config import XGBOOST_MIN_CONFIDENCE
from src.middleware.sender import send_alert
from src.middleware.email_notifier import AnomalyEmailNotifier
from src.middleware.simulator import (
    SCENARIOS, DEMO_SCENARIOS, simulate_data,
    get_demo_phase, get_demo_total_iterations,
)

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
    debug_data: bool = False,
    demo_scenario: int = None,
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
    demo_scenario : int or None
        If set, run a predefined demo scenario (1 or 2) instead of cycling
    """
    dry_run = not send
    scenario_cycle = list(SCENARIOS.keys())

    # Demo mode overrides max_iter and disables live
    if demo_scenario is not None:
        demo_info = DEMO_SCENARIOS[demo_scenario]
        demo_total = get_demo_total_iterations(demo_scenario)
        if max_iter is None:
            max_iter = demo_total
        live = False  # demo always uses simulated data

    # ── Banner ────────────────────────────────────────────────────
    print("=" * 70)
    print("  ZabbixAIOps Middleware — Real-Time Anomaly Detection")
    print("=" * 70)
    if demo_scenario is not None:
        print(f"  Scenario:  #{demo_scenario} — {demo_info['name']}")
        print(f"  Detail:    {demo_info['description']}")
        print(f"  Phases:    {len(demo_info['phases'])} phases, {demo_total} iterations total")
        for i, phase in enumerate(demo_info['phases'], 1):
            print(f"             [{i}] {phase['label']} ({phase['iterations']} iter, {phase['scenario']})")
    else:
        print(f"  Mode:      {'LIVE (Zabbix API)' if live else 'SIMULATED'}")
    print(f"  Sender:    {'REAL (zabbix_sender)' if send else 'DRY RUN'}")
    print(f"  Debug:     {'ON (print fetched data)' if debug_data else 'OFF'}")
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

    # ── XGBoost classifier (Stage 2 — attack classification) ──────
    classifier = load_classifier()
    if classifier:
        print(f"  XGBoost:   loaded ({len(classifier.attack_types)} attack classes)")
    else:
        print(f"  XGBoost:   disabled or not found (Stage 2 skipped)")

    # ── Email notifier (loosely-coupled, self-contained) ──────────
    notifier = AnomalyEmailNotifier()
    if notifier.enabled:
        print(f"  Email:     ON → {len(notifier.recipients)} recipient(s), "
              f"{notifier._tracker.required_hits} hits in {notifier._tracker.window_sec}s window")
    else:
        print(f"  Email:     OFF (set ALERT_EMAIL_ENABLED=true in .env)")

    # ── Temporal smoother (prevents single-spike false alarms) ────
    smoother = SeveritySmoother(window=3, min_hits=2)
    print(f"  Smoother:  window={smoother.window}, min_hits={smoother.min_hits}")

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
            ts = datetime.now().strftime('%H:%M:%S')

            # ── Determine scenario ────────────────────────────────
            if demo_scenario is not None:
                scenario, phase_label, _ = get_demo_phase(demo_scenario, iteration)
                print(f"[{ts}] -- Iter {iteration}/{max_iter} "
                      f"\033[36m[{phase_label}]\033[0m ", end="")
            else:
                scenario = scenario_cycle[(iteration - 1) % len(scenario_cycle)]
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
            seqs, df_proc = preprocess(df, scaler, feature_cols, hp['window_size'])

            # ── DEBUG: print prediction input data ────────────────
            if debug_data:
                df_debug = df_proc[['timestamp'] + feature_cols].copy()
                print(f"\n┌{'─' * 68}┐")
                print(f"│ {'DEBUG — Prediction Input':^66s} │")
                print(f"├{'─' * 68}┤")
                print(f"│  Source:    {source:<54s} │")
                print(f"│  Rows:     {len(df_debug):<54d} │")
                print(f"│  Features: {len(feature_cols):<54d} │")
                print(f"│  Windows:  {len(seqs):<54d} │")
                print(f"├{'─' * 68}┤")
                print(f"│ {'Feature':>30s} │ {'Min':>10s} │ {'Max':>10s} │ {'Mean':>10s} │")
                print(f"├{'─' * 68}┤")
                for col in feature_cols:
                    vals = df_debug[col]
                    print(f"│ {col:>30s} │ {vals.min():>10.2f} │ {vals.max():>10.2f} │ {vals.mean():>10.2f} │")
                print(f"├{'─' * 68}┤")
                print(f"│ Last {min(5, len(df_debug))} rows (raw values before scaling):{' ' * 25}│")
                print(f"├{'─' * 68}┤")
                tail = df_debug.tail(5)
                with pd.option_context('display.max_columns', None, 'display.width', 200,
                                       'display.float_format', '{:.4f}'.format):
                    for line in tail.to_string(index=False).split('\n'):
                        print(f"│  {line:<66s} │")
                print(f"└{'─' * 68}┘\n")

            # ── PREDICT ───────────────────────────────────────────
            preds = predict(model, seqs, device, thresholds)
            latest = preds[-1]

            # ── SMOOTH (temporal smoothing — prevent single-spike false alarms)
            latest = smoother.smooth(latest)

            # ── CLASSIFY (Stage 2 — XGBoost attack type) ─────────
            if classifier and latest['is_anomaly']:
                try:
                    cls_results = classify_attack(
                        classifier, model, seqs[-1:], device, feature_cols,
                    )
                    raw_type = cls_results[0]['attack_type']
                    raw_conf = cls_results[0]['confidence']
                    raw_probs = cls_results[0].get('probabilities', {})

                    # Confidence gating: reject low-confidence classifications
                    if raw_conf < XGBOOST_MIN_CONFIDENCE:
                        latest['attack_type'] = 'uncertain'
                        latest['attack_confidence'] = raw_conf
                        latest['attack_type_raw'] = raw_type
                    else:
                        latest['attack_type'] = raw_type
                        latest['attack_confidence'] = raw_conf
                    latest['probabilities'] = raw_probs
                except Exception as e:
                    logger.warning(f"XGBoost classification failed: {e}")
                    latest['attack_type'] = 'unknown'
                    latest['attack_confidence'] = 0.0
                    latest['probabilities'] = {}
            else:
                latest['attack_type'] = 'normal'
                latest['attack_confidence'] = 1.0
                latest['probabilities'] = {}

            # ── Color-coded severity output ───────────────────────
            sev = latest['severity']
            score = latest['anomaly_score']
            c = _SEV_COLORS.get(sev, '0')
            raw_sev = latest.get('raw_severity', sev)
            smooth_note = f" (raw={raw_sev})" if raw_sev != sev else ""
            print(f"| {source:<20s} | score={score:>10.6f} | "
                  f"\033[{c}m{sev:<10s}\033[0m{smooth_note} | "
                  f"attack={latest['attack_type']:<20s} | ", end="")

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

            # ── EMAIL NOTIFICATION (loosely-coupled) ──────────────
            email_result = notifier.record(latest, source)
            if email_result['notified']:
                print(f"         ✉ {email_result['message']}")
            elif latest['is_anomaly'] and notifier.enabled:
                logger.debug(f"Email: {email_result['message']}")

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
