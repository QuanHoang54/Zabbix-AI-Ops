#!/usr/bin/env python3
"""
ZabbixAIOps — All-in-One Multi-Client Setup

For every host listed in ``ZABBIX_HOSTNAMES`` (.env), this script:
  1. Verifies the host exists in Zabbix (or creates it with the Linux template)
  2. Creates the 6 AI trapper items   (ai.anomaly.*)
  3. Creates the 3 severity triggers  (Warning / High / Disaster)
  4. Creates a per-host AI dashboard  ("AIOps — <hostname>")

Idempotent — safe to re-run. Existing items / triggers / dashboards are skThis script must be runipped.

Usage:
    python setup_clients.py                     # dry-run preview
    python setup_clients.py --apply             # actually create everything
    python setup_clients.py --apply --hosts h1,h2  # override host list
    python setup_clients.py --cleanup --apply   # delete AI artifacts on all hosts
"""

import argparse
import os
import sys
from typing import List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAMES, dashboard_name,
)

# Re-use the rich dashboard/items/triggers implementation
from setup_zabbix_dashboard import ZabbixSetup, TRAPPER_ITEMS, TRIGGER_DEFS

# Re-use the API client for host provisioning
_SRC_DIR = os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src')
sys.path.insert(0, _SRC_DIR)
from utils.zabbix_api import ZabbixAPIClient

LINUX_TEMPLATE = "Linux by Zabbix agent"
DEFAULT_HOSTGROUP = "Linux servers"
DEFAULT_AGENT_PORT = "10050"


# ══════════════════════════════════════════════════════════════════
# Host provisioning (uses ZabbixAPIClient — supports Zabbix 7.x auth)
# ══════════════════════════════════════════════════════════════════

def _ensure_host(zapi: ZabbixAPIClient, hostname: str, agent_ip: str = None) -> str:
    """Create the host if it doesn't exist; link Linux template + group. Returns hostid."""
    existing = zapi._call_api('host.get', {
        'output': ['hostid', 'host'],
        'filter': {'host': [hostname]},
    })
    if existing:
        print(f"    [host]    '{hostname}' exists (id={existing[0]['hostid']})")
        return existing[0]['hostid']

    # Resolve / create host group
    groups = zapi._call_api('hostgroup.get', {
        'output': ['groupid'], 'filter': {'name': [DEFAULT_HOSTGROUP]},
    })
    if groups:
        group_id = groups[0]['groupid']
    else:
        group_id = zapi._call_api('hostgroup.create', {'name': DEFAULT_HOSTGROUP})['groupids'][0]

    # Resolve template (best-effort)
    template_ids = []
    tmpls = zapi._call_api('template.get', {
        'output': ['templateid'], 'filter': {'host': [LINUX_TEMPLATE]},
    })
    if tmpls:
        template_ids = [{'templateid': tmpls[0]['templateid']}]

    params = {
        'host': hostname,
        'name': hostname,
        'interfaces': [{
            'type': 1, 'main': 1, 'useip': 1,
            'ip': agent_ip or '127.0.0.1',
            'dns': '', 'port': DEFAULT_AGENT_PORT,
        }],
        'groups': [{'groupid': group_id}],
    }
    if template_ids:
        params['templates'] = template_ids

    result = zapi._call_api('host.create', params)
    host_id = result['hostids'][0]
    tmpl_note = f" + template '{LINUX_TEMPLATE}'" if template_ids else " (no template — import it manually)"
    print(f"    [host]    created '{hostname}' (id={host_id}){tmpl_note}")
    return host_id


# ══════════════════════════════════════════════════════════════════
# Per-host setup orchestration
# ══════════════════════════════════════════════════════════════════

def setup_one(setup: ZabbixSetup, prov_zapi: ZabbixAPIClient, hostname: str, *, dry_run: bool):
    """Run the 4-step setup for a single host."""
    print(f"\n  {'─' * 60}")
    print(f"  Host: {hostname}")
    print(f"  {'─' * 60}")

    if dry_run:
        print(f"    [DRY] Would ensure host, create 6 trappers, 3 triggers, dashboard.")
        return

    # 1. Ensure host exists
    _ensure_host(prov_zapi, hostname)

    # 2. Trapper items
    setup.create_trapper_items(hostname)

    # 3. Triggers (note: TRIGGER_DEFS is built with global ZABBIX_HOST,
    #    so we patch expressions per-host)
    _patched_triggers = []
    for trig in TRIGGER_DEFS:
        new = dict(trig)
        # Replace any /<old_host>/ with /<hostname>/ in expression
        import re
        new['expression'] = re.sub(r'/[^/]+/ai\.anomaly', f'/{hostname}/ai.anomaly', trig['expression'])
        _patched_triggers.append(new)

    # Temporarily monkey-patch TRIGGER_DEFS for create_triggers
    import setup_zabbix_dashboard as _szd
    _orig = _szd.TRIGGER_DEFS
    _szd.TRIGGER_DEFS = _patched_triggers
    try:
        setup.create_triggers(hostname)
    finally:
        _szd.TRIGGER_DEFS = _orig

    # 4. Per-host dashboard
    setup.create_dashboard(hostname, dashboard_name=dashboard_name(hostname))


def cleanup_one(setup: ZabbixSetup, hostname: str, *, dry_run: bool):
    print(f"\n  {'─' * 60}")
    print(f"  Cleanup host: {hostname}")
    print(f"  {'─' * 60}")
    if dry_run:
        print(f"    [DRY] Would delete dashboard '{dashboard_name(hostname)}', AI triggers, AI items.")
        return
    setup.cleanup(hostname, dashboard_name=dashboard_name(hostname))


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main() -> int:
    parser = argparse.ArgumentParser(
        description='All-in-one multi-client Zabbix AI setup',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_clients.py                     # dry-run preview
  python setup_clients.py --apply             # set up every host in ZABBIX_HOSTNAMES
  python setup_clients.py --apply --hosts h1,h2
  python setup_clients.py --cleanup --apply   # remove AI artifacts on all hosts
        """,
    )
    parser.add_argument('--apply', action='store_true', help='Actually run (otherwise dry-run)')
    parser.add_argument('--cleanup', action='store_true', help='Delete AI artifacts instead of creating')
    parser.add_argument('--hosts', type=str, default=None,
                        help='Comma-separated host list (overrides ZABBIX_HOSTNAMES)')
    args = parser.parse_args()

    hosts: List[str] = (
        [h.strip() for h in args.hosts.split(',') if h.strip()]
        if args.hosts else list(ZABBIX_HOSTNAMES)
    )
    if not hosts:
        print("ERROR: no hosts to set up. Set ZABBIX_HOSTNAMES in .env or pass --hosts")
        return 2

    dry_run = not args.apply
    mode = 'CLEANUP' if args.cleanup else 'SETUP'

    print("=" * 70)
    print("  ZabbixAIOps — Multi-Client Setup")
    print("=" * 70)
    print(f"  Server:    {ZABBIX_SERVER_URL}")
    print(f"  Mode:      {mode} {'(DRY RUN)' if dry_run else '(LIVE)'}")
    print(f"  Hosts:     [{len(hosts)}] " + ", ".join(hosts))
    print("=" * 70)

    # Two API sessions — ZabbixSetup uses raw requests, ZabbixAPIClient is for host.create
    setup = ZabbixSetup(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    prov = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)

    try:
        if not dry_run:
            setup.login()
            prov.login()

        for h in hosts:
            try:
                if args.cleanup:
                    cleanup_one(setup, h, dry_run=dry_run)
                else:
                    setup_one(setup, prov, h, dry_run=dry_run)
            except Exception as e:
                print(f"  [ERROR] {h}: {e}")

        print(f"\n{'=' * 70}")
        if dry_run:
            print("  Dry-run complete. Re-run with --apply to execute.")
        else:
            print(f"  {mode} complete for {len(hosts)} host(s).")
            if not args.cleanup:
                print(f"  Next: python precheck_clients.py --apply")
        print(f"{'=' * 70}")

    finally:
        try:
            if not dry_run:
                setup.logout()
                prov.logout()
        except Exception:
            pass

    return 0


if __name__ == '__main__':
    sys.exit(main())
