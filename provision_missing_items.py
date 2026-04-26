#!/usr/bin/env python3
"""
One-shot provisioner: create the AI-pipeline raw items that are missing
on each host listed in ZABBIX_HOSTNAMES.

For every key in ZABBIX_MONITOR_ITEM_KEYS that does not already exist on
a host, create it as a passive Zabbix-agent item (type=0). Idempotent:
existing items are skipped.

Run after `deploy/agent_userparams/install.sh` has been executed on the
target host (so the UserParameter keys actually resolve).

Usage:
    python provision_missing_items.py            # dry-run
    python provision_missing_items.py --apply    # actually create
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

_SRC_DIR = os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src')
sys.path.insert(0, _SRC_DIR)

from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD, ZABBIX_HOSTNAMES,
)
from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS

# Item value-type constants (Zabbix)
FLOAT, UNSIGNED = 0, 3

# Keys that are float (rates, percentages); everything else is unsigned int.
FLOAT_KEYS = {
    'system.cpu.util[,user]', 'system.cpu.util[,system]',
    'system.cpu.util[,iowait]', 'system.cpu.util[,idle]',
    'vfs.fs.size[/,pused]',
    'vfs.dev.read.rate[sda]', 'vfs.dev.write.rate[sda]',
    'net.if.in["ens33"]', 'net.if.out["ens33"]',
    'apache.req.rate',
}

DELAY = '60s'
HISTORY = '90d'
TRENDS = '365d'


def _agent_iface_id(zapi: ZabbixAPIClient, host_id: str) -> str:
    ifaces = zapi._call_api('hostinterface.get', {
        'hostids': host_id,
        'output': ['interfaceid', 'type'],
    })
    for ifc in ifaces:
        if str(ifc.get('type')) == '1':
            return ifc['interfaceid']
    return '0'


def _provision_host(zapi: ZabbixAPIClient, hostname: str, apply: bool) -> Dict:
    hosts = zapi._call_api('host.get', {
        'output': ['hostid'], 'filter': {'host': [hostname]},
    })
    if not hosts:
        print(f"  [{hostname}] not found in Zabbix — skip")
        return {'created': 0, 'skipped': 0, 'missing_before': 0}
    host_id = hosts[0]['hostid']

    items = zapi._call_api('item.get', {
        'hostids': host_id,
        'output': ['itemid', 'key_'],
    })
    have = {it['key_'] for it in items}
    missing = [k for k in ZABBIX_MONITOR_ITEM_KEYS if k not in have]

    print(f"\n── {hostname} ── missing {len(missing)}/"
          f"{len(ZABBIX_MONITOR_ITEM_KEYS)}")
    if not missing:
        return {'created': 0, 'skipped': 0, 'missing_before': 0}

    iface_id = _agent_iface_id(zapi, host_id)
    created = 0
    for key in missing:
        vtype = FLOAT if key in FLOAT_KEYS else UNSIGNED
        if not apply:
            print(f"  [DRY] would create  key={key}  value_type={vtype}")
            continue
        try:
            zapi._call_api('item.create', {
                'name': f'AI raw: {key}',
                'key_': key,
                'hostid': host_id,
                'type': 0,                  # 0 = Zabbix agent (passive)
                'value_type': vtype,
                'delay': DELAY,
                'history': HISTORY,
                'trends': TRENDS,
                'interfaceid': iface_id,
                'description': 'Auto-provisioned by provision_missing_items.py '
                               'for the ZabbixAIOps real-time pipeline.',
            })
            print(f"  [OK]   {key}")
            created += 1
        except Exception as exc:
            print(f"  [ERR]  {key}  → {exc}")
    return {'created': created, 'skipped': len(missing) - created,
            'missing_before': len(missing)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--apply', action='store_true',
                   help='Actually create items (default: dry-run).')
    p.add_argument('--hosts', help='Comma-sep host list (default: ZABBIX_HOSTNAMES).')
    args = p.parse_args()

    hosts = [h.strip() for h in args.hosts.split(',')] if args.hosts else ZABBIX_HOSTNAMES
    print(f'Server: {ZABBIX_SERVER_URL}\nHosts:  {hosts}\n'
          f'Mode:   {"APPLY" if args.apply else "DRY-RUN"}')

    with ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD) as zapi:
        for h in hosts:
            _provision_host(zapi, h, args.apply)

    print('\nDone.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
