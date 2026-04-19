#!/usr/bin/env python3
"""
ZabbixAIOps Middleware — Real-Time Anomaly Detection

Entry point for the real-time pipeline:
  Fetch metrics → Preprocess → LSTM Predict → Send results back to Zabbix

Usage:
    python run_middleware.py                         # simulated demo, dry-run
    python run_middleware.py --interval 30           # custom interval
    python run_middleware.py --max-iter 5            # stop after 5 iterations
    python run_middleware.py --live                  # real Zabbix API, dry-run sender
    python run_middleware.py --live --send           # full production mode
    python run_middleware.py --scenario 1            # gradual escalation demo
    python run_middleware.py --scenario 2            # email alert trigger demo

Configuration:
    Copy .env.example → .env and edit Zabbix connection settings.
"""

import argparse
import sys
import os

# Ensure project root is on sys.path for `src.*` imports
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.middleware.runner import run_loop
from src.middleware.config import get_config_summary, DEFAULT_INTERVAL


def main():
    parser = argparse.ArgumentParser(
        description='ZabbixAIOps Middleware — Real-Time Anomaly Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_middleware.py                    Simulated demo (dry-run)
  python run_middleware.py --live             Live Zabbix fetch (dry-run sender)
  python run_middleware.py --live --send      Full production mode
  python run_middleware.py --max-iter 4       Run 4 iterations then stop
  python run_middleware.py --scenario 1       Gradual escalation (Normal → Disaster)
  python run_middleware.py --scenario 2       Email alert trigger demo
  python run_middleware.py --scenario 3       DDoS flood attack
  python run_middleware.py --scenario 4       Ransomware encryption
  python run_middleware.py --scenario 5       Data exfiltration
  python run_middleware.py --scenario 6       Memory leak
  python run_middleware.py --scenario 7       Fork bomb
  python run_middleware.py --scenario 8       Disk failure
        """,
    )
    parser.add_argument(
        '--interval', type=int, default=DEFAULT_INTERVAL,
        help=f'Seconds between iterations (default: {DEFAULT_INTERVAL})',
    )
    parser.add_argument(
        '--max-iter', type=int, default=None,
        help='Stop after N iterations (default: infinite)',
    )
    parser.add_argument(
        '--live', action='store_true',
        help='Fetch from real Zabbix API instead of simulation',
    )
    parser.add_argument(
        '--send', action='store_true',
        help='Actually send results via zabbix_sender (not dry-run)',
    )
    parser.add_argument(
        '--debug-data', action='store_true',
        help='Print fetched metric data to terminal before prediction (debug)',
    )
    parser.add_argument(
        '--scenario', type=int, choices=list(range(1, 9)), default=None,
        help='Run a predefined demo scenario: '
             '1 = Gradual escalation, 2 = Email alert, '
             '3 = DDoS, 4 = Ransomware, 5 = Exfiltration, '
             '6 = Memory leak, 7 = Fork bomb, 8 = Disk failure',
    )
    parser.add_argument(
        '--config', action='store_true',
        help='Print current configuration and exit',
    )
    args = parser.parse_args()

    if args.config:
        print("Current configuration:")
        print(get_config_summary())
        return 0

    run_loop(
        interval=args.interval,
        max_iter=args.max_iter,
        live=args.live,
        send=args.send,
        debug_data=args.debug_data,
        demo_scenario=args.scenario,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
