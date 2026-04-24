#!/usr/bin/env python3
"""
Setup Zabbix AIOps Dashboard, Trapper Items, and Triggers via API.

Usage:
    python setup_zabbix_dashboard.py --all          # Create everything
    python setup_zabbix_dashboard.py --dashboard     # Dashboard only
    python setup_zabbix_dashboard.py --items         # Trapper items only
    python setup_zabbix_dashboard.py --triggers      # Triggers only
    python setup_zabbix_dashboard.py --cleanup       # Delete AI dashboard + items + triggers
"""

import argparse
import json
import sys
import os
import requests

# ── Load config from .env or defaults ─────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))
except ImportError:
    pass

ZABBIX_URL = os.getenv('ZABBIX_SERVER_URL', 'http://192.168.8.147')
ZABBIX_USER = os.getenv('ZABBIX_API_USER', 'Admin')
ZABBIX_PASS = os.getenv('ZABBIX_API_PASSWORD', 'zabbix')
ZABBIX_HOST = os.getenv('ZABBIX_HOSTNAME', 'Ubuntu-quannh')

DASHBOARD_NAME = 'AIOps — Anomaly Detection'

# Apache-log feature item keys — must match setup_apache_log_items.APACHE_LOG_ITEMS
# and src/pipeline/preprocessing.ZABBIX_COLUMN_MAP.  If these items exist on
# the target host, the dashboard creator adds an extra "SQL Injection
# detection" panel that graphs them in real time.
APACHE_LOG_ITEM_KEYS = {
    'sqli':    r'log.count[/var/log/apache2/other_vhosts_access.log,"(?i)(union|select|0x|--|/\*|xp_|sleep\(|benchmark\(|or 1=1|%27|%22)",60,,skip,,]',
    '5xx':     r'log.count[/var/log/apache2/other_vhosts_access.log,"\" 5[0-9]{2} ",60,,skip,,]',
    '4xx':     r'log.count[/var/log/apache2/other_vhosts_access.log,"\" 4[0-9]{2} ",60,,skip,,]',
    'reqs':    r'log.count[/var/log/apache2/other_vhosts_access.log,,60,,skip,,]',
}

# ── Trapper item definitions ──────────────────────────────────────
TRAPPER_ITEMS = [
    {'name': 'AI: Anomaly Score',       'key': 'ai.anomaly.score',            'value_type': 0, 'units': ''},       # float
    {'name': 'AI: Anomaly Severity',    'key': 'ai.anomaly.severity',         'value_type': 4, 'units': ''},       # text
    {'name': 'AI: Anomaly Severity Code','key': 'ai.anomaly.severity_code',   'value_type': 3, 'units': ''},       # unsigned
    {'name': 'AI: Anomaly Details (JSON)','key': 'ai.anomaly.details',        'value_type': 4, 'units': ''},       # text
    {'name': 'AI: Attack Type',         'key': 'ai.anomaly.attack_type',      'value_type': 4, 'units': ''},       # text
    {'name': 'AI: Attack Confidence',   'key': 'ai.anomaly.attack_confidence','value_type': 0, 'units': ''},       # float
]

# ── Trigger definitions ───────────────────────────────────────────
TRIGGER_DEFS = [
    {
        'description': 'AI: Disaster anomaly detected',
        'expression': f'last(/{ZABBIX_HOST}/ai.anomaly.severity_code)>=5',
        'priority': 5,  # Disaster
    },
    {
        'description': 'AI: High severity anomaly',
        'expression': f'last(/{ZABBIX_HOST}/ai.anomaly.severity_code)>=4',
        'priority': 4,  # High
    },
    {
        'description': 'AI: Warning anomaly',
        'expression': f'last(/{ZABBIX_HOST}/ai.anomaly.severity_code)>=2',
        'priority': 2,  # Warning
    },
]


# ══════════════════════════════════════════════════════════════════
# Zabbix API Helper
# ══════════════════════════════════════════════════════════════════
class ZabbixSetup:
    def __init__(self, url, user, password):
        self.api_url = url.rstrip('/') + '/api_jsonrpc.php'
        self.user = user
        self.password = password
        self.auth = None
        self._rid = 0

    def _call(self, method, params=None):
        self._rid += 1
        payload = {
            'jsonrpc': '2.0',
            'method': method,
            'params': params or {},
            'id': self._rid,
        }
        if self.auth and method not in ('user.login', 'apiinfo.version'):
            payload['auth'] = self.auth
        r = requests.post(self.api_url, json=payload,
                          headers={'Content-Type': 'application/json-rpc'}, timeout=30)
        r.raise_for_status()
        data = r.json()
        if 'error' in data:
            err = data['error']
            raise RuntimeError(f"Zabbix API [{err.get('code')}]: {err.get('message')} — {err.get('data')}")
        return data['result']

    def login(self):
        self.auth = self._call('user.login', {'username': self.user, 'password': self.password})
        ver = self._call('apiinfo.version', [])
        print(f"  Connected to Zabbix {ver}")
        return self

    def logout(self):
        if self.auth:
            try: self._call('user.logout', [])
            except: pass

    # ── Helpers ────────────────────────────────────────────────────

    def get_host_id(self, hostname):
        hosts = self._call('host.get', {'filter': {'host': [hostname]}, 'output': ['hostid']})
        if not hosts:
            raise ValueError(f"Host '{hostname}' not found")
        return hosts[0]['hostid']

    def get_items_by_key(self, host_id, keys):
        items = self._call('item.get', {
            'hostids': host_id,
            'filter': {'key_': keys},
            'output': ['itemid', 'key_', 'name'],
        })
        return {i['key_']: i for i in items}

    # ── Create Trapper Items ──────────────────────────────────────

    def create_trapper_items(self, hostname):
        print(f"\n{'='*60}")
        print(f"  Creating Trapper Items on '{hostname}'")
        print(f"{'='*60}")

        host_id = self.get_host_id(hostname)
        existing = self.get_items_by_key(host_id, [i['key'] for i in TRAPPER_ITEMS])

        created, skipped = 0, 0
        for item_def in TRAPPER_ITEMS:
            if item_def['key'] in existing:
                print(f"  [SKIP] {item_def['key']} (already exists)")
                skipped += 1
                continue

            self._call('item.create', {
                'name': item_def['name'],
                'key_': item_def['key'],
                'hostid': host_id,
                'type': 2,             # Zabbix trapper
                'value_type': item_def['value_type'],
                'units': item_def['units'],
                'history': '90d',
                'trends': '365d' if item_def['value_type'] in (0, 3) else '0',
            })
            print(f"  [OK]   {item_def['key']}")
            created += 1

        print(f"\n  Done: {created} created, {skipped} skipped")
        return existing | self.get_items_by_key(host_id, [i['key'] for i in TRAPPER_ITEMS])

    # ── Create Triggers ───────────────────────────────────────────

    def create_triggers(self, hostname):
        print(f"\n{'='*60}")
        print(f"  Creating Triggers for '{hostname}'")
        print(f"{'='*60}")

        # Check existing triggers
        existing = self._call('trigger.get', {
            'host': hostname,
            'output': ['description', 'triggerid'],
            'search': {'description': 'AI:'},
        })
        existing_names = {t['description'] for t in existing}

        created, skipped = 0, 0
        for trig in TRIGGER_DEFS:
            if trig['description'] in existing_names:
                print(f"  [SKIP] {trig['description']} (already exists)")
                skipped += 1
                continue

            self._call('trigger.create', {
                'description': trig['description'],
                'expression': trig['expression'],
                'priority': trig['priority'],
            })
            print(f"  [OK]   {trig['description']}")
            created += 1

        print(f"\n  Done: {created} created, {skipped} skipped")

    # ── Create Dashboard ──────────────────────────────────────────

    def create_dashboard(self, hostname, dashboard_name=None):
        """Create per-host AI dashboard. ``dashboard_name`` defaults to global ``DASHBOARD_NAME``."""
        dash_name = dashboard_name or DASHBOARD_NAME
        print(f"\n{'='*60}")
        print(f"  Creating Dashboard: '{dash_name}'")
        print(f"{'='*60}")

        # Check if dashboard already exists (exact-name match to avoid collisions)
        existing = self._call('dashboard.get', {
            'output': ['dashboardid', 'name'],
            'search': {'name': dash_name}, 'searchByAny': False,
        })
        existing = [d for d in existing if d['name'] == dash_name]
        if existing:
            print(f"  Dashboard already exists (id={existing[0]['dashboardid']}). Skipping.")
            print(f"  Use --cleanup first to recreate.")
            return

        host_id = self.get_host_id(hostname)
        items = self.get_items_by_key(host_id, [i['key'] for i in TRAPPER_ITEMS])

        if not items:
            print("  ERROR: No trapper items found. Run --items first.")
            return

        def get_itemid(key):
            return items[key]['itemid'] if key in items else None

        # Build widget list
        # Zabbix dashboard grid: 24 columns wide, rows are 70px each
        widgets = []

        # Row 1: Status bar — 3 widgets across
        # Widget: Severity (Item value)
        sev_id = get_itemid('ai.anomaly.severity')
        if sev_id:
            widgets.append({
                'type': 'item',
                'name': 'Current Severity',
                'x': 0, 'y': 0, 'width': 8, 'height': 4,
                'fields': [
                    {'type': 0, 'name': 'itemid', 'value': sev_id},
                    {'type': 0, 'name': 'show', 'value': '1'},     # show description
                    {'type': 0, 'name': 'show', 'value': '2'},     # show value
                    {'type': 0, 'name': 'show', 'value': '3'},     # show time
                ],
            })

        # Widget: Attack Type (Item value)
        atk_id = get_itemid('ai.anomaly.attack_type')
        if atk_id:
            widgets.append({
                'type': 'item',
                'name': 'Detected Attack',
                'x': 8, 'y': 0, 'width': 8, 'height': 4,
                'fields': [
                    {'type': 0, 'name': 'itemid', 'value': atk_id},
                    {'type': 0, 'name': 'show', 'value': '1'},
                    {'type': 0, 'name': 'show', 'value': '2'},
                    {'type': 0, 'name': 'show', 'value': '3'},
                ],
            })

        # Widget: Attack Confidence (Gauge)
        conf_id = get_itemid('ai.anomaly.attack_confidence')
        if conf_id:
            widgets.append({
                'type': 'gauge',
                'name': 'Attack Confidence',
                'x': 16, 'y': 0, 'width': 8, 'height': 4,
                'fields': [
                    {'type': 0, 'name': 'itemid', 'value': conf_id},
                    {'type': 1, 'name': 'min', 'value': '0'},
                    {'type': 1, 'name': 'max', 'value': '1'},
                ],
            })

        # Row 2: Anomaly Score Graph (full width)
        score_id = get_itemid('ai.anomaly.score')
        if score_id:
            widgets.append({
                'type': 'svggraph',
                'name': 'AI Anomaly Score',
                'x': 0, 'y': 4, 'width': 24, 'height': 5,
                'fields': [
                    {'type': 0, 'name': 'ds.0.itemids', 'value': score_id},
                    {'type': 1, 'name': 'ds.0.hosts.0', 'value': hostname},
                    {'type': 0, 'name': 'ds.0.type', 'value': '0'},      # line
                    {'type': 1, 'name': 'ds.0.color', 'value': 'FF465C'},
                    {'type': 0, 'name': 'ds.0.fill', 'value': '3'},
                    {'type': 1, 'name': 'time_period.from', 'value': 'now-1h'},
                ],
            })

        # Row 3: Severity Code Graph (full width)
        scode_id = get_itemid('ai.anomaly.severity_code')
        if scode_id:
            widgets.append({
                'type': 'svggraph',
                'name': 'Severity Code Over Time',
                'x': 0, 'y': 9, 'width': 24, 'height': 4,
                'fields': [
                    {'type': 0, 'name': 'ds.0.itemids', 'value': scode_id},
                    {'type': 1, 'name': 'ds.0.hosts.0', 'value': hostname},
                    {'type': 0, 'name': 'ds.0.type', 'value': '1'},      # staircase
                    {'type': 1, 'name': 'ds.0.color', 'value': 'FFB347'},
                    {'type': 0, 'name': 'ds.0.fill', 'value': '5'},
                    {'type': 1, 'name': 'time_period.from', 'value': 'now-1h'},
                ],
            })

        # Row 4: Details log (Plain text, full width)
        det_id = get_itemid('ai.anomaly.details')
        if det_id:
            widgets.append({
                'type': 'plaintext',
                'name': 'AI Detection Details (JSON)',
                'x': 0, 'y': 13, 'width': 24, 'height': 5,
                'fields': [
                    {'type': 0, 'name': 'itemids', 'value': det_id},
                    {'type': 0, 'name': 'show_lines', 'value': '20'},
                    {'type': 0, 'name': 'show_as_html', 'value': '0'},
                ],
            })

        # ── Row 5+: SQL Injection detection panel (only if Apache-log
        #          items have been provisioned on the host via
        #          setup_apache_log_items.py).  Lives at y=18 onward so
        #          it doesn't overlap with the existing AI widgets.
        sqli_items = self.get_items_by_key(host_id, list(APACHE_LOG_ITEM_KEYS.values()))
        if sqli_items:
            print(f"  Found {len(sqli_items)} Apache-log items — adding SQL Injection panel")
            # Map back from key → friendly handle
            key_to_handle = {v: k for k, v in APACHE_LOG_ITEM_KEYS.items()}
            handle_to_id = {
                key_to_handle[item['key_']]: item['itemid']
                for item in sqli_items.values()
            }

            # Section title (use a graph as a header band)
            # Each Apache-log feature gets its own small staircase graph.
            sqli_widgets = [
                ('sqli', 'SQLi pattern matches /min', 'FF465C',  0),
                ('5xx',  'HTTP 5xx /min',             'FFB347',  6),
                ('4xx',  'HTTP 4xx /min',             '4DB6AC', 12),
                ('reqs', 'HTTP requests /min',        '7986CB', 18),
            ]
            for handle, title, colour, x in sqli_widgets:
                iid = handle_to_id.get(handle)
                if not iid:
                    continue
                widgets.append({
                    'type': 'svggraph',
                    'name': title,
                    'x': x, 'y': 18, 'width': 6, 'height': 5,
                    'fields': [
                        {'type': 0, 'name': 'ds.0.itemids', 'value': iid},
                        {'type': 1, 'name': 'ds.0.hosts.0', 'value': hostname},
                        {'type': 0, 'name': 'ds.0.type', 'value': '1'},     # staircase
                        {'type': 1, 'name': 'ds.0.color', 'value': colour},
                        {'type': 0, 'name': 'ds.0.fill', 'value': '5'},
                        {'type': 1, 'name': 'time_period.from', 'value': 'now-1h'},
                    ],
                })

        # Create the dashboard
        try:
            result = self._call('dashboard.create', {
                'name': dash_name,
                'display_period': 60,
                'auto_start': 1,
                'pages': [{
                    'name': 'AI Anomaly Detection',
                    'widgets': widgets,
                }],
            })
            dash_id = result['dashboardids'][0]
            print(f"\n  Dashboard created (id={dash_id})")
            print(f"  Widgets: {len(widgets)}")
            print(f"\n  View at: {ZABBIX_URL}/zabbix/zabbix.php?action=dashboard.view&dashboardid={dash_id}")
        except RuntimeError as e:
            if 'gauge' in str(e).lower():
                print(f"\n  Note: 'gauge' widget not supported in your Zabbix version.")
                print(f"  Retrying without gauge widget...")
                widgets = [w for w in widgets if w['type'] != 'gauge']
                # Shift confidence to Item value
                if conf_id:
                    widgets.insert(2, {
                        'type': 'item',
                        'name': 'Attack Confidence',
                        'x': 16, 'y': 0, 'width': 8, 'height': 4,
                        'fields': [
                            {'type': 0, 'name': 'itemid', 'value': conf_id},
                            {'type': 0, 'name': 'show', 'value': '1'},
                            {'type': 0, 'name': 'show', 'value': '2'},
                            {'type': 0, 'name': 'show', 'value': '3'},
                        ],
                    })
                result = self._call('dashboard.create', {
                    'name': dash_name,
                    'display_period': 60,
                    'auto_start': 1,
                    'pages': [{'name': 'AI Anomaly Detection', 'widgets': widgets}],
                })
                dash_id = result['dashboardids'][0]
                print(f"  Dashboard created (id={dash_id})")
                print(f"  View at: {ZABBIX_URL}/zabbix/zabbix.php?action=dashboard.view&dashboardid={dash_id}")
            else:
                raise

    # ── Cleanup ───────────────────────────────────────────────────

    def cleanup(self, hostname, dashboard_name=None):
        dash_name = dashboard_name or DASHBOARD_NAME
        print(f"\n{'='*60}")
        print(f"  Cleanup: Removing AI dashboard, triggers, items for '{hostname}'")
        print(f"{'='*60}")

        # Delete dashboard (exact name match)
        dashboards = self._call('dashboard.get', {
            'output': ['dashboardid', 'name'],
            'search': {'name': dash_name}, 'searchByAny': False,
        })
        dashboards = [d for d in dashboards if d['name'] == dash_name]
        for d in dashboards:
            self._call('dashboard.delete', [d['dashboardid']])
            print(f"  [DEL] Dashboard: {d['name']} (id={d['dashboardid']})")

        # Delete triggers
        triggers = self._call('trigger.get', {
            'host': hostname,
            'output': ['triggerid', 'description'],
            'search': {'description': 'AI:'},
        })
        for t in triggers:
            self._call('trigger.delete', [t['triggerid']])
            print(f"  [DEL] Trigger: {t['description']}")

        # Delete items
        host_id = self.get_host_id(hostname)
        items = self.get_items_by_key(host_id, [i['key'] for i in TRAPPER_ITEMS])
        for key, item in items.items():
            self._call('item.delete', [item['itemid']])
            print(f"  [DEL] Item: {key}")

        print(f"\n  Cleanup complete.")


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description='Setup Zabbix AIOps Dashboard via API')
    parser.add_argument('--all', action='store_true', help='Create items + triggers + dashboard')
    parser.add_argument('--items', action='store_true', help='Create trapper items only')
    parser.add_argument('--triggers', action='store_true', help='Create triggers only')
    parser.add_argument('--dashboard', action='store_true', help='Create dashboard only')
    parser.add_argument('--cleanup', action='store_true', help='Delete AI dashboard + items + triggers')
    parser.add_argument('--url', default=ZABBIX_URL, help=f'Zabbix URL (default: {ZABBIX_URL})')
    parser.add_argument('--user', default=ZABBIX_USER, help=f'Zabbix user (default: {ZABBIX_USER})')
    parser.add_argument('--host', default=ZABBIX_HOST, help=f'Zabbix hostname (default: {ZABBIX_HOST})')
    args = parser.parse_args()

    if not any([args.all, args.items, args.triggers, args.dashboard, args.cleanup]):
        parser.print_help()
        sys.exit(1)

    zapi = ZabbixSetup(args.url, args.user, ZABBIX_PASS)

    print(f"\n  Connecting to {args.url} as '{args.user}'...")
    zapi.login()

    try:
        if args.cleanup:
            zapi.cleanup(args.host)
            return

        if args.all or args.items:
            zapi.create_trapper_items(args.host)

        if args.all or args.triggers:
            zapi.create_triggers(args.host)

        if args.all or args.dashboard:
            zapi.create_dashboard(args.host)

        print(f"\n{'='*60}")
        print(f"  Setup complete!")
        print(f"{'='*60}")
    finally:
        zapi.logout()


if __name__ == '__main__':
    main()
