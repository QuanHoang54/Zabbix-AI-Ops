#!/usr/bin/env python3
"""
ZabbixAIOps — Pre-Live Prerequisite Check (per host).

Verifies that every host listed in ``ZABBIX_HOSTNAMES`` is ready for
real-time AI prediction. For each host the following are checked:

  [HOST]     host exists in Zabbix and is enabled
  [RAW]      all 17 monitored items exist (ZABBIX_MONITOR_ITEM_KEYS)
  [DATA]     each raw item received data within the last FETCH_MINUTES
  [TRAPPER]  all 6 AI trapper items exist (ai.anomaly.*)

A timestamped report is written to ``logs/precheck_report_<ts>.log``.
Exit code 0 = all hosts pass; non-zero = at least one host failed (which
gates ``run_middleware.py --live``).

Usage:
    python precheck_clients.py            # run check, write report, print summary
    python precheck_clients.py --hosts h1,h2
    python precheck_clients.py --quiet    # only write the report file
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAMES, FETCH_MINUTES, TRAPPER_KEYS,
)

_SRC_DIR = os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src')
sys.path.insert(0, _SRC_DIR)
from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS

LOG_DIR = Path(PROJECT_ROOT) / 'logs'

CHECKS = ('HOST', 'RAW', 'DATA', 'TRAPPER')


# ══════════════════════════════════════════════════════════════════
# Per-host check
# ══════════════════════════════════════════════════════════════════

def check_host(zapi: ZabbixAPIClient, hostname: str, log: logging.Logger) -> Dict:
    """Run all 4 checks. Returns dict {check: (status, detail), ...} + 'ok'."""
    result = {'hostname': hostname, 'checks': {}, 'ok': True}

    def record(check: str, ok: bool, detail: str):
        result['checks'][check] = (ok, detail)
        result['ok'] = result['ok'] and ok
        log.info(f"  [{check:7s}] {'PASS' if ok else 'FAIL'} — {detail}")

    # 1. HOST exists + enabled
    try:
        hosts = zapi._call_api('host.get', {
            'output': ['hostid', 'host', 'status'],
            'filter': {'host': [hostname]},
        })
        if not hosts:
            record('HOST', False, f"host '{hostname}' not found in Zabbix")
            return result
        host_id = hosts[0]['hostid']
        # status: 0 = monitored, 1 = unmonitored
        if int(hosts[0].get('status', 0)) != 0:
            record('HOST', False, f"host '{hostname}' exists but is disabled (status=1)")
        else:
            record('HOST', True, f"host '{hostname}' (id={host_id}) monitored")
    except Exception as e:
        record('HOST', False, f"API error: {e}")
        return result

    # 2. RAW items present
    try:
        items = zapi._call_api('item.get', {
            'hostids': host_id,
            'filter': {'key_': ZABBIX_MONITOR_ITEM_KEYS},
            'output': ['itemid', 'key_', 'lastclock', 'lastvalue', 'state'],
        })
        item_by_key = {it['key_']: it for it in items}
        missing = [k for k in ZABBIX_MONITOR_ITEM_KEYS if k not in item_by_key]
        if missing:
            record('RAW', False, f"missing {len(missing)}/{len(ZABBIX_MONITOR_ITEM_KEYS)}: "
                                  f"{', '.join(missing[:5])}{' …' if len(missing) > 5 else ''}")
        else:
            record('RAW', True, f"all {len(ZABBIX_MONITOR_ITEM_KEYS)} monitored items present")
    except Exception as e:
        record('RAW', False, f"API error: {e}")
        return result

    # 3. DATA freshness — each raw item must have a lastclock within FETCH_MINUTES
    cutoff = int(time.time()) - FETCH_MINUTES * 60
    stale, no_data = [], []
    for k in ZABBIX_MONITOR_ITEM_KEYS:
        it = item_by_key.get(k)
        if not it:
            continue
        lc = int(it.get('lastclock') or 0)
        if lc == 0:
            no_data.append(k)
        elif lc < cutoff:
            stale.append((k, lc))
    if no_data or stale:
        msg_parts = []
        if no_data:
            msg_parts.append(f"{len(no_data)} item(s) have no data: {', '.join(no_data[:3])}")
        if stale:
            oldest = min(s[1] for s in stale)
            age_min = (int(time.time()) - oldest) / 60
            msg_parts.append(f"{len(stale)} item(s) stale (oldest {age_min:.1f} min ago)")
        record('DATA', False, "; ".join(msg_parts))
    else:
        record('DATA', True, f"all items have fresh data (within {FETCH_MINUTES} min)")

    # 4. TRAPPER items
    try:
        trapper_keys = list(TRAPPER_KEYS.values())
        items = zapi._call_api('item.get', {
            'hostids': host_id,
            'filter': {'key_': trapper_keys, 'type': 2},  # type 2 = trapper
            'output': ['itemid', 'key_'],
        })
        present = {it['key_'] for it in items}
        missing = [k for k in trapper_keys if k not in present]
        if missing:
            record('TRAPPER', False, f"missing {len(missing)}/{len(trapper_keys)}: "
                                       f"{', '.join(missing)}  → run setup_clients.py --apply")
        else:
            record('TRAPPER', True, f"all {len(trapper_keys)} AI trapper items present")
    except Exception as e:
        record('TRAPPER', False, f"API error: {e}")

    return result


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def _setup_logger(log_path: Path, quiet: bool) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('precheck')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(fh)

    if not quiet:
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(sh)
    return logger


def run_precheck(hosts: List[str], quiet: bool = False) -> int:
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = LOG_DIR / f'precheck_report_{ts}.log'
    log = _setup_logger(log_path, quiet)

    log.info("=" * 70)
    log.info("  ZabbixAIOps — Pre-Live Prerequisite Report")
    log.info("=" * 70)
    log.info(f"  Server:  {ZABBIX_SERVER_URL}")
    log.info(f"  Hosts:   [{len(hosts)}] " + ", ".join(hosts))
    log.info(f"  Window:  last {FETCH_MINUTES} minute(s) for data freshness")
    log.info(f"  Report:  {log_path}")
    log.info("=" * 70)

    zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    try:
        zapi.login()
    except Exception as e:
        log.error(f"FATAL: cannot connect to Zabbix API: {e}")
        return 3

    results: List[Dict] = []
    try:
        for h in hosts:
            log.info(f"\n── {h} {'─' * (66 - len(h))}")
            results.append(check_host(zapi, h, log))
    finally:
        try:
            zapi.logout()
        except Exception:
            pass

    # Summary table
    log.info("\n" + "=" * 70)
    log.info("  SUMMARY")
    log.info("=" * 70)
    header = f"  {'Host':<24s} | " + " | ".join(f"{c:^7s}" for c in CHECKS) + " | RESULT"
    log.info(header)
    log.info("  " + "-" * (len(header) - 2))
    n_pass = 0
    for r in results:
        cells = []
        for c in CHECKS:
            ok, _ = r['checks'].get(c, (False, '—'))
            cells.append(f"{'PASS' if ok else 'FAIL':^7s}")
        verdict = 'READY' if r['ok'] else 'NOT READY'
        log.info(f"  {r['hostname']:<24s} | " + " | ".join(cells) + f" | {verdict}")
        if r['ok']:
            n_pass += 1
    log.info("  " + "-" * (len(header) - 2))
    log.info(f"  TOTAL: {n_pass}/{len(results)} host(s) ready")
    log.info("=" * 70)

    if n_pass == len(results):
        log.info("\n✓  All hosts ready. Safe to run: python run_middleware.py --live --send")
        return 0
    log.info("\n✗  Some hosts are NOT READY. Fix issues above, then re-run this check.")
    log.info(f"   See full report: {log_path}")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Pre-live prerequisite check for ZabbixAIOps multi-client setup',
    )
    parser.add_argument('--hosts', type=str, default=None,
                        help='Comma-separated host list (overrides ZABBIX_HOSTNAMES)')
    parser.add_argument('--quiet', action='store_true',
                        help='Only write the report file (no stdout)')
    args = parser.parse_args()

    hosts: List[str] = (
        [h.strip() for h in args.hosts.split(',') if h.strip()]
        if args.hosts else list(ZABBIX_HOSTNAMES)
    )
    if not hosts:
        print("ERROR: no hosts to check. Set ZABBIX_HOSTNAMES in .env or pass --hosts")
        return 2

    return run_precheck(hosts, quiet=args.quiet)


if __name__ == '__main__':
    sys.exit(main())
