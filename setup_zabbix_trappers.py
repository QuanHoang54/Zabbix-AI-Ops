#!/usr/bin/env python3
"""
Setup Zabbix Trapper Items for ZabbixAIOps Middleware

Creates the 6 trapper items on the Zabbix host that the middleware's sender.py
pushes AI anomaly detection results to.  Uses the Zabbix 7.x JSON-RPC API.

Trapper items created:
  ai.anomaly.score           (float)   — reconstruction error score
  ai.anomaly.severity        (text)    — Normal / Warning / High / Disaster
  ai.anomaly.severity_code   (integer) — 0 / 2 / 4 / 5
  ai.anomaly.details         (text)    — JSON blob with full context
  ai.anomaly.attack_type     (text)    — XGBoost-classified attack type
  ai.anomaly.attack_confidence (float) — classification confidence

Usage:
    python setup_zabbix_trappers.py              # dry-run (shows what would be created)
    python setup_zabbix_trappers.py --apply      # actually create items on Zabbix
    python setup_zabbix_trappers.py --delete     # remove the trapper items

Configuration is read from .env / src.middleware.config.
"""

import argparse
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.middleware.config import (
    ZABBIX_SERVER_URL,
    ZABBIX_API_USER,
    ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAME,
    TRAPPER_KEYS,
)

# Re-use the existing Zabbix API client
_SRC_DIR = os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src')
sys.path.insert(0, _SRC_DIR)
from utils.zabbix_api import ZabbixAPIClient


# ══════════════════════════════════════════════════════════════════
# Trapper item definitions
# ══════════════════════════════════════════════════════════════════

# Zabbix item value_type constants
FLOAT = 0       # Numeric (float)
CHARACTER = 1   # Character (up to 255 chars)
UNSIGNED = 3    # Numeric (unsigned)
TEXT = 4        # Text (unlimited)

TRAPPER_ITEMS = [
    {
        'key': TRAPPER_KEYS['anomaly_score'],
        'name': 'AI: Anomaly Score',
        'value_type': FLOAT,
        'description': 'LSTM autoencoder reconstruction error (anomaly score). '
                       'Higher values indicate stronger anomalies.',
        'units': '',
    },
    {
        'key': TRAPPER_KEYS['severity'],
        'name': 'AI: Anomaly Severity',
        'value_type': CHARACTER,
        'description': 'Severity classification: Normal, Warning, High, or Disaster.',
        'units': '',
    },
    {
        'key': TRAPPER_KEYS['severity_code'],
        'name': 'AI: Anomaly Severity Code',
        'value_type': UNSIGNED,
        'description': 'Numeric severity code matching Zabbix trigger severity '
                       '(0=Normal, 2=Warning, 4=High, 5=Disaster).',
        'units': '',
    },
    {
        'key': TRAPPER_KEYS['details'],
        'name': 'AI: Anomaly Details (JSON)',
        'value_type': TEXT,
        'description': 'Full anomaly context as JSON: score, severity, action, '
                       'attack type, probabilities, timestamp.',
        'units': '',
    },
    {
        'key': TRAPPER_KEYS['attack_type'],
        'name': 'AI: Attack Type',
        'value_type': CHARACTER,
        'description': 'XGBoost-classified attack type (e.g. cpu_spike, net_flood, '
                       'disk_storm, normal).',
        'units': '',
    },
    {
        'key': TRAPPER_KEYS['attack_confidence'],
        'name': 'AI: Attack Confidence',
        'value_type': FLOAT,
        'description': 'Confidence score (0.0–1.0) of the XGBoost attack classification.',
        'units': '',
    },
]


# ══════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════

def _get_host_id(zapi: ZabbixAPIClient) -> str:
    """Resolve hostname → hostid."""
    return zapi.get_host_id(ZABBIX_HOSTNAME)


def _get_existing_trapper_items(zapi: ZabbixAPIClient, host_id: str) -> dict:
    """Return dict of key_ → item for existing AI trapper items on the host."""
    target_keys = [item['key'] for item in TRAPPER_ITEMS]
    items = zapi._call_api('item.get', {
        'hostids': host_id,
        'filter': {'key_': target_keys},
        'output': ['itemid', 'key_', 'name', 'type', 'value_type'],
    })
    return {item['key_']: item for item in items}


def setup_trappers(zapi: ZabbixAPIClient, dry_run: bool = True) -> dict:
    """
    Create all 6 trapper items on the Zabbix host.

    Parameters
    ----------
    zapi : authenticated ZabbixAPIClient
    dry_run : if True, only print what would be done

    Returns
    -------
    dict with 'created', 'skipped', 'errors' lists
    """
    host_id = _get_host_id(zapi)
    existing = _get_existing_trapper_items(zapi, host_id)

    created, skipped, errors = [], [], []

    for item_def in TRAPPER_ITEMS:
        key = item_def['key']
        if key in existing:
            skipped.append(key)
            print(f"  [SKIP]   {key:<35s} already exists (itemid={existing[key]['itemid']})")
            continue

        if dry_run:
            print(f"  [DRY]    {key:<35s} would be created (type=trapper, "
                  f"value_type={item_def['value_type']})")
            created.append(key)
            continue

        # Zabbix item.create — type 2 = trapper
        try:
            result = zapi._call_api('item.create', {
                'hostid': host_id,
                'name': item_def['name'],
                'key_': key,
                'type': 2,                     # trapper
                'value_type': item_def['value_type'],
                'description': item_def['description'],
                'units': item_def.get('units', ''),
                'history': '90d',
                'trends': '365d' if item_def['value_type'] in (FLOAT, UNSIGNED) else '0',
                'trapper_hosts': '',           # accept from any sender
            })
            itemid = result['itemids'][0]
            created.append(key)
            print(f"  [OK]     {key:<35s} created (itemid={itemid})")
        except Exception as e:
            errors.append((key, str(e)))
            print(f"  [ERROR]  {key:<35s} {e}")

    return {'created': created, 'skipped': skipped, 'errors': errors}


def delete_trappers(zapi: ZabbixAPIClient, dry_run: bool = True) -> dict:
    """
    Remove all AI trapper items from the Zabbix host.

    Parameters
    ----------
    zapi : authenticated ZabbixAPIClient
    dry_run : if True, only print what would be done

    Returns
    -------
    dict with 'deleted', 'not_found' lists
    """
    host_id = _get_host_id(zapi)
    existing = _get_existing_trapper_items(zapi, host_id)

    deleted, not_found = [], []

    for item_def in TRAPPER_ITEMS:
        key = item_def['key']
        if key not in existing:
            not_found.append(key)
            print(f"  [SKIP]   {key:<35s} not found on host")
            continue

        itemid = existing[key]['itemid']
        if dry_run:
            print(f"  [DRY]    {key:<35s} would be deleted (itemid={itemid})")
            deleted.append(key)
            continue

        try:
            zapi._call_api('item.delete', [itemid])
            deleted.append(key)
            print(f"  [DEL]    {key:<35s} deleted (itemid={itemid})")
        except Exception as e:
            print(f"  [ERROR]  {key:<35s} {e}")

    return {'deleted': deleted, 'not_found': not_found}


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Setup Zabbix trapper items for ZabbixAIOps AI results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_zabbix_trappers.py               Show what would be created (dry-run)
  python setup_zabbix_trappers.py --apply        Create trapper items on Zabbix
  python setup_zabbix_trappers.py --delete       Delete AI trapper items
  python setup_zabbix_trappers.py --delete --apply  Actually delete items
        """,
    )
    parser.add_argument(
        '--apply', action='store_true',
        help='Actually create/delete items (without this flag, dry-run only)',
    )
    parser.add_argument(
        '--delete', action='store_true',
        help='Delete AI trapper items instead of creating them',
    )
    args = parser.parse_args()

    dry_run = not args.apply
    mode = 'DELETE' if args.delete else 'CREATE'

    print("=" * 65)
    print("  ZabbixAIOps — Trapper Item Setup")
    print("=" * 65)
    print(f"  Server:    {ZABBIX_SERVER_URL}")
    print(f"  Host:      {ZABBIX_HOSTNAME}")
    print(f"  Mode:      {mode} {'(DRY RUN)' if dry_run else '(LIVE)'}")
    print(f"  Items:     {len(TRAPPER_ITEMS)}")
    print("=" * 65)
    print()

    try:
        zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
        # api_version() must be called BEFORE login (no auth token)
        version = zapi.api_version()
        print(f"  Connected to Zabbix API v{version}")
        zapi.login()
        print()

        if args.delete:
            result = delete_trappers(zapi, dry_run=dry_run)
            print(f"\n  Summary: {len(result['deleted'])} deleted, "
                  f"{len(result['not_found'])} not found")
        else:
            result = setup_trappers(zapi, dry_run=dry_run)
            print(f"\n  Summary: {len(result['created'])} created, "
                  f"{len(result['skipped'])} already exist, "
                  f"{len(result['errors'])} errors")

        if dry_run:
            print("\n  (This was a dry run. Add --apply to execute.)")

        zapi.logout()

    except Exception as e:
        print(f"\n  [FATAL] {e}")
        return 1

    print()
    if not dry_run and not args.delete:
        print("  Trapper items are ready. You can verify them in Zabbix Frontend:")
        print(f"    {ZABBIX_SERVER_URL}/zabbix.php?action=item.list"
              f"&filter_hostids[]={{host_id}}&filter_name=AI")
        print()
        print("  Test with: python run_middleware.py --max-iter 1")

    return 0


if __name__ == '__main__':
    sys.exit(main())
