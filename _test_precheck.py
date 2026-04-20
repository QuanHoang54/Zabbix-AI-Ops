"""Quick precheck test with mocked Zabbix API."""
import sys
import os
import time
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Users', 'tonydinh', 'src'))

from precheck_clients import check_host
from src.middleware.config import TRAPPER_KEYS
from utils.zabbix_api import ZABBIX_MONITOR_ITEM_KEYS


class MockZapi:
    def __init__(self, scenario):
        self.s = scenario
        self.host = None

    def _call_api(self, method, params):
        if method == 'host.get':
            self.host = params.get('filter', {}).get('host', [None])[0]
            if not self.s.get('exists', True):
                return []
            return [{'hostid': '1001', 'host': self.host,
                     'status': str(self.s.get('status', 0))}]
        if method == 'item.get':
            keys = params.get('filter', {}).get('key_', [])
            now = int(time.time())
            if set(keys) == set(ZABBIX_MONITOR_ITEM_KEYS):
                items = []
                for i, k in enumerate(keys):
                    if k in self.s.get('missing_raw', []):
                        continue
                    if k in self.s.get('no_data', []):
                        lc = 0
                    elif k in self.s.get('stale', []):
                        lc = now - 9999
                    else:
                        lc = now - 30
                    items.append({'itemid': str(2000 + i), 'key_': k,
                                  'lastclock': str(lc), 'lastvalue': '1.0', 'state': '0'})
                return items
            if params.get('filter', {}).get('type') == 2:
                tk = list(TRAPPER_KEYS.values())
                return [{'itemid': str(3000 + i), 'key_': k}
                        for i, k in enumerate(tk)
                        if k not in self.s.get('missing_trappers', [])]
            return []
        return []


log = logging.getLogger('test')
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())

scenarios = [
    ('perfect-host', {}, True),
    ('ghost', {'exists': False}, False),
    ('disabled-host', {'status': 1}, False),
    ('bad-trappers', {'missing_trappers': ['ai.anomaly.attack_type', 'ai.anomaly.attack_confidence']}, False),
    ('stale-host', {'stale': ZABBIX_MONITOR_ITEM_KEYS[:3]}, False),
    ('partial-raw', {'missing_raw': ZABBIX_MONITOR_ITEM_KEYS[-6:]}, False),
]

results = []
for name, scen, expected_ok in scenarios:
    print(f"\n--- Scenario: {name} (expected OK={expected_ok}) ---")
    zapi = MockZapi(scen)
    r = check_host(zapi, name, log)
    status = "PASS" if r['ok'] == expected_ok else "FAIL"
    print(f">>> RESULT OK={r['ok']}  expected={expected_ok}  [{status}]")
    results.append((name, status))

print("\n" + "=" * 50)
print("TEST SUMMARY")
print("=" * 50)
for name, status in results:
    print(f"  {name:<24s} {status}")
fails = sum(1 for _, s in results if s == 'FAIL')
print(f"\n  Total: {len(results)-fails}/{len(results)} passed")
sys.exit(0 if fails == 0 else 1)
