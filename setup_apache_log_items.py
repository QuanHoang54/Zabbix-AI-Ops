#!/usr/bin/env python3
"""
Setup Apache-log Zabbix Agent Items for SQL-Injection Detection
================================================================
Creates the 4 Zabbix agent items on the target host that feed the AI
middleware's SQL-injection detector.  The items use Zabbix agent's
built-in ``log.count[]`` so no custom UserParameters are required —
just the official zabbix-agent2 package.

Items created (must match src/pipeline/preprocessing.ZABBIX_COLUMN_MAP):

  http_sqli_pattern_count  log.count[/var/log/apache2/other_vhosts_access.log,
                                     "(?i)(union|select|0x|--|/\\*|xp_|sleep\\(|
                                     benchmark\\(|or 1=1|%27|%22)",60,,skip,,]
  http_5xx_count           log.count[/var/log/apache2/other_vhosts_access.log,
                                     "\\" 5[0-9]{2} ",60,,skip,,]
  http_4xx_count           log.count[/var/log/apache2/other_vhosts_access.log,
                                     "\\" 4[0-9]{2} ",60,,skip,,]
  http_req_rate            log.count[/var/log/apache2/other_vhosts_access.log,
                                     ,60,,skip,,]

Prerequisite on the target host (Quân's machine):
  1. Apache logging to /var/log/apache2/other_vhosts_access.log (Debian/Ubuntu default
     when vhosts are configured — see /etc/apache2/conf-enabled/other-vhosts-access-log.conf).
  2. The zabbix-agent user must be able to read the log file. Easiest:
        sudo usermod -aG adm zabbix
        sudo systemctl restart zabbix-agent2
  3. The host must already exist in Zabbix (see setup_clients.py).

Usage:
    python setup_apache_log_items.py                # dry-run preview
    python setup_apache_log_items.py --apply        # actually create items
    python setup_apache_log_items.py --apply --host Ubuntu-quannh
    python setup_apache_log_items.py --delete --apply
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.middleware.config import (
    ZABBIX_SERVER_URL,
    ZABBIX_API_USER,
    ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAME,
)
from setup_zabbix_dashboard import ZabbixSetup


# Zabbix item value_type constants
FLOAT = 0
UNSIGNED = 3

# Item update interval — same as the existing system metrics (60s).
UPDATE_INTERVAL = '60s'

# History/trends retention.
HISTORY = '90d'
TRENDS = '365d'

# All four items use the same log file.  Adjust here if your distro stores
# vhost access logs under a different path (e.g. /var/log/httpd/access_log
# on RHEL/CentOS); also update ZABBIX_COLUMN_MAP and seed_new_features.py
# to keep the keys consistent across the codebase.
APACHE_LOG_PATH = '/var/log/apache2/other_vhosts_access.log'

APACHE_LOG_ITEMS = [
    {
        'key': (
            f'log.count[{APACHE_LOG_PATH},'
            r'"(?i)(union|select|0x|--|/\*|xp_|sleep\(|benchmark\(|or 1=1|%27|%22)"'
            ',60,,skip,,]'
        ),
        'name': 'AI feature: HTTP SQLi pattern count (per 60s)',
        'value_type': UNSIGNED,
        'description': (
            'Count of access-log lines containing common SQL-injection tokens '
            '(union, select, 0x, --, /*, xp_, sleep(), benchmark(), or 1=1, %27, %22). '
            'Should be ~0 under normal usage; spikes during sqlmap / curl-loop attacks. '
            'Consumed by the AI middleware as feature `http_sqli_pattern_count`.'
        ),
    },
    {
        'key': (
            f'log.count[{APACHE_LOG_PATH},'
            r'"\" 5[0-9]{2} "'
            ',60,,skip,,]'
        ),
        'name': 'AI feature: HTTP 5xx response count (per 60s)',
        'value_type': UNSIGNED,
        'description': (
            'Count of HTTP 5xx responses in the Apache vhost access log. '
            'Spikes when malformed SQL payloads crash the application. '
            'Consumed by the AI middleware as feature `http_5xx_count`.'
        ),
    },
    {
        'key': (
            f'log.count[{APACHE_LOG_PATH},'
            r'"\" 4[0-9]{2} "'
            ',60,,skip,,]'
        ),
        'name': 'AI feature: HTTP 4xx response count (per 60s)',
        'value_type': UNSIGNED,
        'description': (
            'Count of HTTP 4xx responses in the Apache vhost access log. '
            'Elevated during scanners that probe many URLs / send invalid params. '
            'Consumed by the AI middleware as feature `http_4xx_count`.'
        ),
    },
    {
        'key': (
            f'log.count[{APACHE_LOG_PATH},,60,,skip,,]'
        ),
        'name': 'AI feature: HTTP request rate (per 60s)',
        'value_type': UNSIGNED,
        'description': (
            'Total request count in the Apache vhost access log per minute. '
            'Sustained high rate is a strong signal for automated attacks. '
            'Consumed by the AI middleware as feature `http_req_rate`.'
        ),
    },
]


def _print_header(title: str) -> None:
    print(f"\n{'='*70}\n  {title}\n{'='*70}")


def _create_items(setup: ZabbixSetup, hostname: str, dry_run: bool) -> None:
    _print_header(f"Create Apache-log items on '{hostname}'")
    if dry_run:
        for it in APACHE_LOG_ITEMS:
            print(f"  [DRY] would create  type=zabbix-agent  key={it['key']}")
        return

    host_id = setup.get_host_id(hostname)
    keys = [it['key'] for it in APACHE_LOG_ITEMS]
    existing = setup.get_items_by_key(host_id, keys)

    created, skipped = 0, 0
    for it in APACHE_LOG_ITEMS:
        if it['key'] in existing:
            print(f"  [SKIP] {it['name']}")
            skipped += 1
            continue
        # log.count[] is only supported by the Zabbix agent ACTIVE check
        # (type=7).  Passive (type=0) returns NOTSUPPORTED.
        # The host's zabbix-agent2 must have ServerActive=<server_ip>.
        setup._call('item.create', {
            'name': it['name'],
            'key_': it['key'],
            'hostid': host_id,
            'type': 7,                 # 7 = Zabbix agent (ACTIVE)
            'value_type': it['value_type'],
            'delay': UPDATE_INTERVAL,
            'history': HISTORY,
            'trends': TRENDS,
            'description': it['description'],
            # Active checks don't strictly need an interface but Zabbix 6.x
            # requires the field; pass the agent interface id.
            'interfaceid': _default_iface_id(setup, host_id),
        })
        print(f"  [OK]   {it['name']}")
        created += 1
    print(f"\n  Done: {created} created, {skipped} skipped")


def _default_iface_id(setup: ZabbixSetup, host_id: str) -> str:
    """Return the agent-type interface id for a host, or '0' if none."""
    ifaces = setup._call('hostinterface.get', {
        'hostids': host_id,
        'output': ['interfaceid', 'type', 'main'],
    })
    for iface in ifaces:
        if iface.get('type') == '1':  # 1 = Zabbix agent
            return iface['interfaceid']
    return '0'


def _delete_items(setup: ZabbixSetup, hostname: str, dry_run: bool) -> None:
    _print_header(f"Delete Apache-log items on '{hostname}'")
    if dry_run:
        for it in APACHE_LOG_ITEMS:
            print(f"  [DRY] would delete  key={it['key']}")
        return

    host_id = setup.get_host_id(hostname)
    keys = [it['key'] for it in APACHE_LOG_ITEMS]
    existing = setup.get_items_by_key(host_id, keys)
    for key, item in existing.items():
        setup._call('item.delete', [item['itemid']])
        print(f"  [DEL] {key}")
    print(f"\n  Deleted: {len(existing)} items")


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Provision Apache-log Zabbix agent items for SQL-injection detection.',
    )
    parser.add_argument('--apply', action='store_true',
                        help='Actually create / delete items (otherwise dry-run).')
    parser.add_argument('--delete', action='store_true',
                        help='Delete the items instead of creating them.')
    parser.add_argument('--host', default=ZABBIX_HOSTNAME,
                        help=f'Zabbix host name (default: {ZABBIX_HOSTNAME})')
    parser.add_argument('--url', default=ZABBIX_SERVER_URL,
                        help=f'Zabbix server URL (default: {ZABBIX_SERVER_URL})')
    parser.add_argument('--user', default=ZABBIX_API_USER,
                        help=f'Zabbix API user (default: {ZABBIX_API_USER})')
    args = parser.parse_args()

    print("=" * 70)
    print("  Apache-log Zabbix Agent Items Setup (SQL Injection)")
    print("=" * 70)
    print(f"  Server:    {args.url}")
    print(f"  Host:      {args.host}")
    print(f"  Mode:      {'DELETE' if args.delete else 'CREATE'}"
          f"  ({'LIVE' if args.apply else 'DRY-RUN'})")
    print(f"  Log file:  {APACHE_LOG_PATH}")

    setup = ZabbixSetup(args.url, args.user, ZABBIX_API_PASSWORD)
    if args.apply:
        setup.login()
    try:
        if args.delete:
            _delete_items(setup, args.host, dry_run=not args.apply)
        else:
            _create_items(setup, args.host, dry_run=not args.apply)
    finally:
        if args.apply:
            setup.logout()

    if not args.apply:
        print("\n  (dry-run) Re-run with --apply to actually create the items.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
