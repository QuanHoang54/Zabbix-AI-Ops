"""
Main runner - multi-host real-time anomaly detection loop.
"""

import sys
import os
import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import torch

from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAMES, ZABBIX_SENDER_IP, ZABBIX_SENDER_PORT,
    FETCH_MINUTES, HOST_WORKERS, XGBOOST_MIN_CONFIDENCE,
    REPORT_INTERVAL_SEC,
    display_name,
)
from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier, classify_attack, SeveritySmoother,
)
from src.middleware.sender import send_alert
from src.middleware.email_notifier import AnomalyEmailNotifier
from src.middleware.simulator import (
    SCENARIOS, DEMO_SCENARIOS, simulate_data,
    get_demo_phase, get_demo_total_iterations,
)
from src.middleware import report_logger

_SRC_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'Users', 'tonydinh', 'src')
sys.path.insert(0, os.path.abspath(_SRC_DIR))
from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS

logger = logging.getLogger(__name__)
_SEV_COLORS = {'Normal': '32', 'Warning': '33', 'High': '31', 'Disaster': '35'}
_print_lock = threading.Lock()


@dataclass
class HostState:
    hostname: str
    smoother: SeveritySmoother = field(default_factory=lambda: SeveritySmoother(window=3, min_hits=2))
    notifier: Optional[AnomalyEmailNotifier] = None

    def configure_smoother(self, disaster_threshold: float, emergency_multiplier: float = 10.0) -> None:
        self.smoother.disaster_threshold = disaster_threshold
        self.smoother.emergency_multiplier = emergency_multiplier


def _process_host(host_state, iteration, scenario, *, live, zapi, model, classifier,
                  scaler, feature_cols, window_size, thresholds, device, dry_run,
                  phase_label=None, debug_data=False):
    hostname = host_state.hostname
    label = display_name(hostname)
    ts = datetime.now().strftime('%H:%M:%S')

    if live and zapi:
        try:
            df = zapi.fetch_latest_metrics(hostname, ZABBIX_MONITOR_ITEM_KEYS, minutes=FETCH_MINUTES)
            source = 'zabbix_api'
        except Exception as e:
            logger.warning(f"[{label}] API error: {e} -> sim:{scenario}")
            df = simulate_data(window_size, scenario)
            source = f'sim:{scenario}'
    else:
        df = simulate_data(window_size, scenario)
        source = f'sim:{scenario}'

    # Capture last fetched feature row for the daily/window report.
    try:
        if df is not None and len(df) > 0:
            _last = df.iloc[-1]
            _feat_ts = None
            if hasattr(df, 'index') and len(df.index) > 0:
                _feat_ts = df.index[-1]
            report_logger.log_features(
                hostname=hostname, display_name=label,
                iteration=iteration, source=source,
                feature_row=_last.to_dict(),
                feature_ts=_feat_ts,
            )
    except Exception as _exc:  # pragma: no cover - logging never breaks loop
        logger.warning(f"[{label}] feature log skipped: {_exc}")

    if debug_data:
        with _print_lock:
            print(f"\n{'─'*70}")
            print(f"  [DEBUG] {label} | iter={iteration} | source={source}")
            print(f"{'─'*70}")
            print(f"  DataFrame shape: {df.shape}  columns: {list(df.columns)}")
            print(f"  Last row (raw fetched values):")
            last = df.iloc[-1].to_dict()
            for k, v in last.items():
                print(f"    {k:<40s} = {v}")

    seqs, _ = preprocess(df, scaler, feature_cols, window_size)

    if debug_data:
        with _print_lock:
            print(f"  Preprocessed seq shape: {seqs.shape}")
            print(f"  Features ({len(feature_cols)}): {feature_cols}")
            import numpy as np
            print(f"  Scaled last-window min/max: {seqs[-1].min():.4f} / {seqs[-1].max():.4f}")

    preds = predict(model, seqs, device, thresholds)

    if debug_data:
        with _print_lock:
            print(f"  LSTM recon scores ({len(preds)} windows):")
            for i, p in enumerate(preds):
                print(f"    [{i}] score={p['anomaly_score']:.6f}  severity={p['severity']}")

    latest = preds[-1]
    latest = host_state.smoother.smooth(latest)

    if debug_data:
        with _print_lock:
            print(f"  After smoother: severity={latest['severity']}  "
                  f"raw={latest.get('raw_severity', latest['severity'])}  "
                  f"emergency={latest.get('emergency_bypass', False)}  "
                  f"smoother_window={host_state.smoother.window}")

    if classifier and latest['is_anomaly']:
        try:
            cls = classify_attack(classifier, model, seqs[-1:], device, feature_cols)[0]
            raw_type, raw_conf = cls['attack_type'], cls['confidence']
            if raw_conf < XGBOOST_MIN_CONFIDENCE:
                latest['attack_type'] = 'uncertain'
                latest['attack_confidence'] = raw_conf
                latest['attack_type_raw'] = raw_type
            else:
                latest['attack_type'] = raw_type
                latest['attack_confidence'] = raw_conf
            latest['probabilities'] = cls.get('probabilities', {})
            if debug_data:
                with _print_lock:
                    print(f"  XGBoost classification:")
                    print(f"    top_class={raw_type}  conf={raw_conf:.4f}  "
                          f"gated={'PASS' if raw_conf >= XGBOOST_MIN_CONFIDENCE else 'BLOCKED (uncertain)'}")
                    probs = cls.get('probabilities', {})
                    if probs:
                        for atk, prob in sorted(probs.items(), key=lambda x: -x[1]):
                            bar = '█' * int(prob * 20)
                            print(f"    {atk:<25s} {prob:>6.2%}  {bar}")
        except Exception as e:
            logger.warning(f"[{label}] XGBoost failed: {e}")
            latest['attack_type'] = 'unknown'
            latest['attack_confidence'] = 0.0
            latest['probabilities'] = {}
    else:
        latest['attack_type'] = 'normal'
        latest['attack_confidence'] = 1.0
        latest['probabilities'] = {}
        if debug_data:
            with _print_lock:
                print(f"  XGBoost: skipped (is_anomaly=False, attack=normal)")

    # Always push trapper data so dashboards reflect current state (incl. Normal
    # heartbeats). send_alert() throttles non-Normal severities via cooldown.
    result = send_alert(prediction=latest, source=source, hostname=hostname,
                        sender_ip=ZABBIX_SENDER_IP, sender_port=ZABBIX_SENDER_PORT,
                        dry_run=dry_run)
    send_msg = result['message']

    # Log prediction for the daily/window report (always, even for Normal).
    try:
        report_logger.log_prediction(
            hostname=hostname, display_name=label,
            iteration=iteration, source=source, phase_label=phase_label,
            severity=latest['severity'],
            raw_severity=latest.get('raw_severity', latest['severity']),
            score=float(latest['anomaly_score']),
            attack_type=latest.get('attack_type', 'unknown'),
            attack_confidence=float(latest.get('attack_confidence', 0.0)),
            is_anomaly=bool(latest.get('is_anomaly', False)),
            emergency_bypass=bool(latest.get('emergency_bypass', False)),
            send_msg=send_msg,
            probabilities=latest.get('probabilities', {}),
        )
    except Exception as _exc:  # pragma: no cover
        logger.warning(f"[{label}] prediction log skipped: {_exc}")

    email_msg = None
    if host_state.notifier is not None:
        er = host_state.notifier.record(latest, f"{label}/{source}")
        # Log every email-notifier outcome for the timeline section.
        try:
            report_logger.log_email(
                hostname=hostname, display_name=label,
                severity=latest['severity'],
                attack_type=latest.get('attack_type', 'unknown'),
                score=float(latest['anomaly_score']),
                notified=bool(er.get('notified', False)),
                message=str(er.get('message', '')),
                recipients=getattr(host_state.notifier, 'recipients', None),
                source=f"{label}/{source}",
            )
        except Exception as _exc:  # pragma: no cover
            logger.warning(f"[{label}] email log skipped: {_exc}")
        if er['notified']:
            email_msg = er['message']
            # Per-host "fresh start" after a classified-attack alert:
            #   - severity smoother history is cleared so the next iteration
            #     evaluates from current score only (no streak tail bleeds in)
            #   - notifier internally cleared its hit-tracker AND
            #     _recent_preds in record() on successful send.
            # Cooldown timer is intentionally preserved to prevent spam.
            host_state.smoother.reset()
            email_msg = (email_msg or '') + ' [smoother reset]'
        elif er['message'].startswith('Tracking') or 'cooldown' in er['message'].lower() \
                or 'failed' in er['message'].lower():
            # Surface useful tracker progress / cooldown / send-failure;
            # stay quiet on routine 'below min severity' / 'no classified attack'.
            email_msg = er['message']

    return {
        'hostname': hostname, 'display_name': label,
        'ts': ts, 'iteration': iteration,
        'phase_label': phase_label, 'source': source,
        'severity': latest['severity'],
        'raw_severity': latest.get('raw_severity', latest['severity']),
        'score': latest['anomaly_score'],
        'attack_type': latest['attack_type'],
        'attack_confidence': latest['attack_confidence'],
        'is_anomaly': latest['is_anomaly'],
        'emergency_bypass': latest.get('emergency_bypass', False),
        'send_msg': send_msg, 'email_msg': email_msg,
    }


def _print_result(r):
    sev = r['severity']
    c = _SEV_COLORS.get(sev, '0')
    smooth_note = f" (raw={r['raw_severity']})" if r['raw_severity'] != sev else ""
    if r.get('emergency_bypass'):
        smooth_note += " [EMERGENCY]"
    phase = f" \033[36m[{r['phase_label']}]\033[0m" if r['phase_label'] else ""
    label = r.get('display_name', r['hostname'])
    suffix = f"  ({r['hostname']})" if label != r['hostname'] else ""
    with _print_lock:
        print(f"[{r['ts']}] {label:<22s}{phase} src={r['source']:<18s} "
              f"score={r['score']:>10.6f} \033[{c}m{r['severity']:<10s}\033[0m{smooth_note} "
              f"attack={r['attack_type']:<18s}{suffix} -> {r['send_msg']}")
        if r['email_msg']:
            print(f"   [email] {label}: {r['email_msg']}")


def _generate_periodic_report(window_seconds: float) -> None:
    """Generate a short report covering the last *window_seconds* and email it."""
    try:
        import generate_report
        hours = max(window_seconds / 3600, 0.1)
        with _print_lock:
            print(f"\n{'─'*78}")
            print(f"  [report] Generating periodic report (last {hours:.1f}h) + email …")
            print(f"{'─'*78}")
        generate_report.main(["--kind", "short", "--hours", f"{hours:.2f}", "--email"])
        with _print_lock:
            print(f"  [report] Done.\n")
    except Exception as exc:
        logger.warning(f"Periodic report generation failed: {exc}")
        with _print_lock:
            print(f"  [report] FAILED: {exc}\n")


def run_loop(interval=60, max_iter=None, live=False, send=False, debug_data=False,
             demo_scenario=None, hostnames=None):
    """Multi-host real-time anomaly detection loop."""
    dry_run = not send
    hosts = hostnames or list(ZABBIX_HOSTNAMES)
    if not hosts:
        raise RuntimeError("No hostnames configured. Set ZABBIX_HOSTNAMES in .env")
    scenario_cycle = list(SCENARIOS.keys())

    demo_info = None
    if demo_scenario is not None:
        demo_info = DEMO_SCENARIOS[demo_scenario]
        demo_total = get_demo_total_iterations(demo_scenario)
        if max_iter is None:
            max_iter = demo_total
        live = False

    print("=" * 78)
    print("  ZabbixAIOps Middleware - Real-Time Multi-Host Anomaly Detection")
    print("=" * 78)
    if demo_info:
        print(f"  Scenario:  #{demo_scenario} - {demo_info['name']}")
    else:
        print(f"  Mode:      {'LIVE (Zabbix API)' if live else 'SIMULATED'}")
    print(f"  Sender:    {'REAL (zabbix_sender)' if send else 'DRY RUN'}")
    host_labels = [
        f"{display_name(h)} ({h})" if display_name(h) != h else h
        for h in hosts
    ]
    print(f"  Hosts:     [{len(hosts)}] " + ", ".join(host_labels))
    print(f"  Workers:   {max(1, min(max(HOST_WORKERS, len(hosts)), 8, len(hosts)))}")
    print(f"  Interval:  {interval}s   Max iter: {max_iter or 'infinite'}")
    print()

    artifacts = load_artifacts()
    hp = artifacts['hyperparameters']
    feature_cols = artifacts['feature_cols']
    thresholds = artifacts['thresholds']
    print(f"  Thresholds: warning={thresholds['warning']:.4f}  high={thresholds['high']:.4f}  disaster={thresholds['disaster']:.4f}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(artifacts, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model:     loaded ({n_params:,} params, device={device})")
    scaler = load_scaler()
    print(f"  Pipeline:  scaler loaded")

    classifier = load_classifier()
    if classifier:
        print(f"  XGBoost:   loaded ({len(classifier.attack_types)} attack classes)")
    else:
        print(f"  XGBoost:   disabled / not found")

    host_states = {h: HostState(hostname=h) for h in hosts}
    # Wire emergency-bypass: catastrophic spikes (>10x disaster threshold)
    # skip smoothing so attacks are caught on the first window.
    _emerg_mult = float(os.getenv('SMOOTHER_EMERGENCY_MULTIPLIER', '10.0'))
    for _hs in host_states.values():
        _hs.configure_smoother(thresholds['disaster'], _emerg_mult)
    print(f"  Smoother:  emergency-bypass when raw_score > {thresholds['disaster'] * _emerg_mult:.2f} "
          f"(disaster x{_emerg_mult:g})")
    sample_notifier = AnomalyEmailNotifier()
    if sample_notifier.enabled:
        print(f"  Email:     ON -> {len(sample_notifier.recipients)} recipient(s) (per-host)")
        for st in host_states.values():
            st.notifier = AnomalyEmailNotifier()
    else:
        print(f"  Email:     OFF (set ALERT_EMAIL_ENABLED=true in .env)")

    zapi = None
    if live:
        try:
            zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
            zapi.login()
            print(f"  Zabbix:    connected to {ZABBIX_SERVER_URL}")
        except Exception as e:
            print(f"  [WARN] Zabbix API failed: {e} - falling back to simulation")
            live = False

    # Periodic report generation (--live --send only)
    _report_enabled = live and send and REPORT_INTERVAL_SEC > 0
    _last_report_ts = time.time()  # start the clock from now
    if _report_enabled:
        print(f"  Reports:   every {REPORT_INTERVAL_SEC}s ({REPORT_INTERVAL_SEC/3600:.1f}h) → email")
    else:
        reason = "disabled" if REPORT_INTERVAL_SEC <= 0 else "only in --live --send mode"
        print(f"  Reports:   OFF ({reason})")

    print(f"\n{'=' * 78}")
    print(f"  Starting loop - press Ctrl+C to stop")
    print(f"{'=' * 78}\n")

    n_workers = max(1, min(max(HOST_WORKERS, len(hosts)), 8, len(hosts)))
    iteration = 0
    try:
        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix='host') as pool:
            while True:
                iteration += 1
                if max_iter and iteration > max_iter:
                    break
                t_start = time.time()
                if demo_scenario is not None:
                    scenario, phase_label, _ = get_demo_phase(demo_scenario, iteration)
                else:
                    scenario = scenario_cycle[(iteration - 1) % len(scenario_cycle)]
                    phase_label = None

                futures = {
                    pool.submit(
                        _process_host, host_states[h], iteration, scenario,
                        live=live, zapi=zapi, model=model, classifier=classifier,
                        scaler=scaler, feature_cols=feature_cols,
                        window_size=hp['window_size'], thresholds=thresholds,
                        device=device, dry_run=dry_run, phase_label=phase_label,
                        debug_data=debug_data,
                    ): h
                    for h in hosts
                }

                for fut in as_completed(futures):
                    host = futures[fut]
                    try:
                        _print_result(fut.result())
                    except Exception as e:
                        with _print_lock:
                            print(f"  [{host}] ERROR in iter {iteration}: {e}")

                # Periodic report generation + email
                if _report_enabled and (time.time() - _last_report_ts) >= REPORT_INTERVAL_SEC:
                    _generate_periodic_report(REPORT_INTERVAL_SEC)
                    _last_report_ts = time.time()

                elapsed = time.time() - t_start
                wait = max(0, interval - elapsed)
                if max_iter and iteration >= max_iter:
                    break
                if wait > 0:
                    time.sleep(wait)
    except KeyboardInterrupt:
        print(f"\n\nStopped after {iteration} iterations")
    finally:
        # Generate a final report covering the session
        if _report_enabled:
            _elapsed_total = time.time() - _last_report_ts
            if _elapsed_total > 60:  # only if at least 1 min of data since last report
                _generate_periodic_report(max(REPORT_INTERVAL_SEC, _elapsed_total))
        if zapi:
            try:
                zapi.logout()
                print("Zabbix session closed")
            except Exception:
                pass

    print(f"\n{'=' * 78}")
    print(f"  Done - {iteration} iterations across {len(hosts)} host(s)")
    print(f"{'=' * 78}")