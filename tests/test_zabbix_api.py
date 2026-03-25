#!/usr/bin/env python3
"""
Test script for Zabbix API client & zabbix_sender integration.

Run from project root:
    python test_zabbix_api.py

Tests:
  1. Module imports
  2. ZabbixAPIClient instantiation
  3. API connectivity & version check
  4. Authentication (user.login)
  5. Host lookup
  6. Item discovery
  7. History fetch (last 10 min)
  8. fetch_latest_metrics → DataFrame
  9. send_to_zabbix_batch (dry run)
 10. Full round-trip: fetch → predict-ready DataFrame → send back
"""

import sys
import os

# Add src to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src'))

# ══════════════════════════════════════════════════════════════════
# Configuration — edit these to match your Zabbix setup
# ══════════════════════════════════════════════════════════════════
ZABBIX_URL      = 'http://192.168.8.147'
ZABBIX_USER     = 'Admin'
ZABBIX_PASSWORD  = 'zabbix'
ZABBIX_HOSTNAME = 'Ubuntu-quannh'

passed = 0
failed = 0


def run_test(name, func):
    """Run a test function, catch exceptions, track pass/fail."""
    global passed, failed
    print(f"\n{name}...")
    try:
        func()
        print(f"   ✓ PASSED")
        passed += 1
    except Exception as e:
        print(f"   ✗ FAILED: {type(e).__name__}: {e}")
        failed += 1


print("=" * 70)
print("  Zabbix API Client — Test Suite")
print("=" * 70)


# ── 1. Imports ────────────────────────────────────────────────────
def test_imports():
    from utils.zabbix_api import (
        ZabbixAPIClient,
        ZABBIX_MONITOR_ITEM_KEYS,
        send_to_zabbix_batch,
    )
    assert len(ZABBIX_MONITOR_ITEM_KEYS) == 14, f"Expected 14 item keys, got {len(ZABBIX_MONITOR_ITEM_KEYS)}"
    print(f"   Imported ZabbixAPIClient, {len(ZABBIX_MONITOR_ITEM_KEYS)} monitor keys, send_to_zabbix_batch")

run_test("1. Module imports", test_imports)

from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS, send_to_zabbix_batch


# ── 2. Instantiation ─────────────────────────────────────────────
zapi = None

def test_instantiation():
    global zapi
    zapi = ZabbixAPIClient(ZABBIX_URL, ZABBIX_USER, ZABBIX_PASSWORD)
    assert zapi.api_url == ZABBIX_URL + '/api_jsonrpc.php'
    assert zapi.auth_token is None
    print(f"   API URL: {zapi.api_url}")

run_test("2. ZabbixAPIClient instantiation", test_instantiation)


# ── 3. API version (no auth) ─────────────────────────────────────
api_version = None

def test_api_version():
    global api_version
    api_version = zapi.api_version()
    assert api_version is not None
    assert api_version.startswith('7'), f"Expected Zabbix 7.x, got {api_version}"
    print(f"   Zabbix version: {api_version}")

run_test("3. API connectivity & version", test_api_version)


# ── 4. Authentication ────────────────────────────────────────────
def test_login():
    zapi.login()
    assert zapi.auth_token is not None
    assert len(zapi.auth_token) == 32, f"Token length: {len(zapi.auth_token)}"
    print(f"   Auth token: {zapi.auth_token[:8]}...{zapi.auth_token[-4:]}")

run_test("4. Authentication (user.login)", test_login)


# ── 5. Host lookup ───────────────────────────────────────────────
host_id = None

def test_host_lookup():
    global host_id
    host_id = zapi.get_host_id(ZABBIX_HOSTNAME)
    assert host_id is not None
    print(f"   Host '{ZABBIX_HOSTNAME}' → hostid={host_id}")

run_test("5. Host lookup", test_host_lookup)


# ── 6. Item discovery ────────────────────────────────────────────
items = None

def test_items():
    global items
    items = zapi.get_items(host_id, search_keys=ZABBIX_MONITOR_ITEM_KEYS)
    assert len(items) > 0, "No items found"
    print(f"   Found {len(items)}/{len(ZABBIX_MONITOR_ITEM_KEYS)} items:")
    for key, item in items.items():
        print(f"     {key:<45s} id={item['itemid']:<6s} last={item['lastvalue']}")

run_test("6. Item discovery", test_items)


# ── 7. History fetch ─────────────────────────────────────────────
def test_history():
    if not items:
        raise RuntimeError("No items — skipping")
    first_item = list(items.values())[0]
    import time as _time
    records = zapi.fetch_history(
        item_ids=[first_item['itemid']],
        value_type=int(first_item['value_type']),
        time_from=int(_time.time()) - 600,
    )
    assert len(records) > 0, "No history records returned"
    print(f"   Got {len(records)} records for item '{first_item['key_']}'")
    print(f"   First: clock={records[0]['clock']} value={records[0]['value']}")
    print(f"   Last:  clock={records[-1]['clock']} value={records[-1]['value']}")

run_test("7. History fetch (last 10 min)", test_history)


# ── 8. fetch_latest_metrics → DataFrame ──────────────────────────
df_metrics = None

def test_fetch_latest_metrics():
    global df_metrics
    df_metrics = zapi.fetch_latest_metrics(ZABBIX_HOSTNAME, ZABBIX_MONITOR_ITEM_KEYS, minutes=10)
    assert df_metrics is not None
    assert 'ts' in df_metrics.columns
    assert len(df_metrics) > 0, "Empty DataFrame returned"
    print(f"   Shape: {df_metrics.shape}")
    print(f"   Columns: {list(df_metrics.columns)}")
    print(f"   Time range: {df_metrics['ts'].min()} → {df_metrics['ts'].max()}")
    # Check all expected item keys are present as columns
    for key in ZABBIX_MONITOR_ITEM_KEYS:
        assert key in df_metrics.columns, f"Missing column: {key}"
    print(f"   All {len(ZABBIX_MONITOR_ITEM_KEYS)} item key columns present ✓")

run_test("8. fetch_latest_metrics → DataFrame", test_fetch_latest_metrics)


# ── 9. send_to_zabbix_batch (dry run) ────────────────────────────
def test_send_dry_run():
    send_data = [
        ('ai.anomaly.score',         '0.1234'),
        ('ai.anomaly.severity',      'Normal'),
        ('ai.anomaly.severity_code', '0'),
        ('ai.anomaly.details',       '{"test": true}'),
    ]
    result = send_to_zabbix_batch(
        hostname=ZABBIX_HOSTNAME,
        send_data=send_data,
        server_ip='192.168.8.147',
        port=10051,
        dry_run=True,
    )
    assert result['success'] is True
    assert result['items_sent'] == 4
    print(f"   Result: {result['message']} ({result['items_sent']} items)")

run_test("9. send_to_zabbix_batch (dry run)", test_send_dry_run)


# ── 10. Round-trip: DataFrame → prediction-ready shape ────────────
def test_round_trip():
    if df_metrics is None:
        raise RuntimeError("No metrics DataFrame — skipping")
    from utils.common_utils import ZABBIX_COLUMN_MAP
    import numpy as np

    # Simulate the preprocessing step
    existing = {k: v for k, v in ZABBIX_COLUMN_MAP.items() if k in df_metrics.columns}
    df = df_metrics.rename(columns=existing)

    assert 'timestamp' in df.columns, "timestamp column missing after rename"

    # Derive features
    if all(c in df.columns for c in ['mem_total_bytes', 'mem_available_bytes']):
        df['mem_used_bytes'] = df['mem_total_bytes'] - df['mem_available_bytes']
        df['mem_used_pct']   = (df['mem_used_bytes'] / df['mem_total_bytes']) * 100
    if all(c in df.columns for c in ['swap_total_bytes', 'swap_free_bytes']):
        df['swap_used_bytes'] = df['swap_total_bytes'] - df['swap_free_bytes']
        df['swap_used_pct']   = np.where(
            df['swap_total_bytes'] > 0,
            (df['swap_used_bytes'] / df['swap_total_bytes']) * 100, 0
        )

    feature_cols = [
        'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
        'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
        'disk_read_rate', 'disk_write_rate', 'net_in_bytes', 'net_out_bytes',
    ]
    for col in feature_cols:
        assert col in df.columns, f"Missing derived feature: {col}"

    print(f"   Preprocessed shape: {df.shape}")
    print(f"   All 11 feature columns present ✓")
    print(f"   Data is ready for LSTM inference")

run_test("10. Round-trip: fetch → preprocess → prediction-ready", test_round_trip)


# ── Cleanup ───────────────────────────────────────────────────────
if zapi and zapi.auth_token:
    zapi.logout()
    print(f"\n   Session closed")

# ── Summary ───────────────────────────────────────────────────────
print("\n" + "=" * 70)
total = passed + failed
if failed == 0:
    print(f"  ✅ All {total} tests passed!")
else:
    print(f"  ⚠️  {passed}/{total} passed, {failed} failed")
print("=" * 70)

sys.exit(0 if failed == 0 else 1)
