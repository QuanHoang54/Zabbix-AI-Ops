"""
Zabbix 7.x API Client & zabbix_sender Integration

Provides:
- ZabbixAPIClient: JSON-RPC client for fetching monitoring metrics (history.get)
- send_to_zabbix_batch: Batch sender for pushing AI results via zabbix_sender trapper
"""

import json
import logging
import os
import subprocess
import tempfile
import time
from datetime import datetime

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# Zabbix Item Keys used by the AI pipeline
# ══════════════════════════════════════════════════════════════════════
ZABBIX_MONITOR_ITEM_KEYS = [
    # ── 14 base metrics (CPU/mem/disk/net) ────────────────────────
    'system.cpu.util[,user]',
    'system.cpu.util[,system]',
    'system.cpu.util[,iowait]',
    'system.cpu.util[,idle]',
    'vm.memory.size[available]',
    'vm.memory.size[total]',
    'system.swap.size[,free]',
    'system.swap.size[,total]',
    'vfs.fs.size[/,pused]',
    'vfs.fs.size[/,used]',
    'vfs.dev.read.rate[sda]',
    'vfs.dev.write.rate[sda]',
    'net.if.in["ens33"]',
    'net.if.out["ens33"]',
    # ── 6 features added for DDoS / brute_force detection ─────────
    'net.tcp.count[,ESTABLISHED]',
    'net.tcp.count[,SYN_RECV]',
    'net.tcp.count[,TIME_WAIT]',
    'proc.num[]',
    'system.cpu.switches',
    # Universal passive UserParameter for SSH brute-force counter (works in
    # both flat-network and DMZ-firewalled topologies).
    'auth.fail.count',
    # ── 4 features added for SQL Injection detection (passive UserParameters) ─
    # See setup_apache_log_items.py and /usr/local/bin/apache_log_count.py on
    # the target host. UserParameters work through the standard passive
    # 10050 channel (no outbound active push required), which is critical
    # for hosts behind a DMZ firewall that blocks port 10051 outbound.
    'apache.sqli.count',
    'apache.5xx.count',
    'apache.4xx.count',
    'apache.req.rate',
]


class ZabbixAPIClient:
    """
    Zabbix 7.x JSON-RPC API client for fetching monitoring metrics.

    Usage
    -----
    >>> with ZabbixAPIClient('http://192.168.8.147', 'Admin', 'zabbix') as zapi:
    ...     df = zapi.fetch_latest_metrics('Ubuntu-quannh', ZABBIX_MONITOR_ITEM_KEYS, minutes=10)
    """

    def __init__(self, server_url, username, password):
        self.api_url = server_url.rstrip('/') + '/api_jsonrpc.php'
        self.username = username
        self.password = password
        self.auth_token = None
        self._request_id = 0

    def _next_id(self):
        self._request_id += 1
        return self._request_id

    def _call_api(self, method, params=None):
        """Make a JSON-RPC 2.0 request to Zabbix API."""
        payload = {
            'jsonrpc': '2.0',
            'method': method,
            'params': params or {},
            'id': self._next_id(),
        }
        if self.auth_token and method != 'user.login':
            payload['auth'] = self.auth_token

        response = requests.post(
            self.api_url,
            json=payload,
            headers={'Content-Type': 'application/json-rpc'},
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()

        if 'error' in result:
            err = result['error']
            raise RuntimeError(
                f"Zabbix API error [{err.get('code')}]: "
                f"{err.get('message')} — {err.get('data')}"
            )
        return result['result']

    # ── Authentication ─────────────────────────────────────────────

    def login(self):
        """Authenticate with Zabbix 7.x (user.login → session token)."""
        self.auth_token = self._call_api('user.login', {
            'username': self.username,
            'password': self.password,
        })
        logger.info("Zabbix API login successful")
        return self

    def logout(self):
        """End the API session."""
        if self.auth_token:
            try:
                self._call_api('user.logout', [])
            except Exception:
                pass
            self.auth_token = None

    def api_version(self):
        """Get Zabbix server API version (no auth required)."""
        return self._call_api('apiinfo.version', [])

    # ── Host & Item Queries ────────────────────────────────────────

    def get_host_id(self, hostname):
        """Get host ID by hostname."""
        hosts = self._call_api('host.get', {
            'filter': {'host': [hostname]},
            'output': ['hostid', 'host', 'name'],
        })
        if not hosts:
            raise ValueError(f"Host '{hostname}' not found in Zabbix")
        return hosts[0]['hostid']

    def get_items(self, host_id, search_keys=None):
        """
        Get items for a host, optionally filtered by key list.

        Returns
        -------
        dict : item_key -> {itemid, key_, name, value_type, ...}
        """
        params = {
            'hostids': host_id,
            'output': ['itemid', 'key_', 'name', 'value_type', 'units', 'lastvalue'],
        }
        if search_keys:
            params['filter'] = {'key_': search_keys}

        items = self._call_api('item.get', params)
        return {item['key_']: item for item in items}

    # ── History Fetch ──────────────────────────────────────────────

    def fetch_history(self, item_ids, value_type=0, time_from=None, time_till=None, limit=10000):
        """
        Fetch history records for given items.

        Parameters
        ----------
        item_ids : list of str
        value_type : int
            0=float, 1=string, 2=log, 3=unsigned int, 4=text
        time_from, time_till : int (unix timestamp)
        limit : int
        """
        params = {
            'itemids': item_ids,
            'history': value_type,
            'sortfield': 'clock',
            'sortorder': 'ASC',
            'limit': limit,
        }
        if time_from:
            params['time_from'] = time_from
        if time_till:
            params['time_till'] = time_till

        return self._call_api('history.get', params)

    def fetch_latest_metrics(self, hostname, item_keys, minutes=10):
        """
        Fetch the last N minutes of metrics and return as a DataFrame.

        The returned DataFrame has a 'ts' column (datetime) and one
        column per Zabbix item key — matching the raw CSV format used
        by the training pipeline.

        Parameters
        ----------
        hostname : str
            Zabbix host name (e.g. 'Ubuntu-quannh')
        item_keys : list of str
            Zabbix item keys to fetch
        minutes : int
            How many minutes of history to retrieve

        Returns
        -------
        pd.DataFrame
        """
        host_id = self.get_host_id(hostname)

        # Resolve item keys → itemids + value_types
        items = self.get_items(host_id, search_keys=item_keys)
        if not items:
            raise ValueError(f"No matching items found for host '{hostname}'")

        found_keys = list(items.keys())
        missing_keys = [k for k in item_keys if k not in found_keys]
        if missing_keys:
            logger.warning(f"Items not found on host: {missing_keys}")

        # Time range
        time_till = int(time.time())
        time_from = time_till - (minutes * 60)

        # Group items by value_type for batch history.get calls
        items_by_vtype = {}
        itemid_to_key = {}
        for key, item in items.items():
            vtype = int(item['value_type'])
            items_by_vtype.setdefault(vtype, []).append(item['itemid'])
            itemid_to_key[item['itemid']] = key

        # Fetch history per value_type group
        all_records = []
        for vtype, ids in items_by_vtype.items():
            records = self.fetch_history(
                item_ids=ids,
                value_type=vtype,
                time_from=time_from,
                time_till=time_till,
            )
            all_records.extend(records)

        if not all_records:
            raise ValueError(
                f"No history data for the last {minutes} min. "
                f"Verify items are enabled and collecting data."
            )

        # Pivot: rows = timestamps, columns = item keys
        rows = {}
        for rec in all_records:
            ts = int(rec['clock'])
            key = itemid_to_key.get(rec['itemid'])
            if key is None:
                continue
            if ts not in rows:
                rows[ts] = {'ts': datetime.fromtimestamp(ts)}
            rows[ts][key] = float(rec['value'])

        df = pd.DataFrame(list(rows.values()))
        df = df.sort_values('ts').reset_index(drop=True)

        # Fill any missing item columns with NaN, then forward-fill
        for key in item_keys:
            if key not in df.columns:
                logger.warning(f"Item '{key}' returned no data — column filled with NaN")
                df[key] = np.nan
        df = df.ffill().bfill()

        return df

    # ── Context Manager ────────────────────────────────────────────

    def __enter__(self):
        self.login()
        return self

    def __exit__(self, *args):
        self.logout()


# ══════════════════════════════════════════════════════════════════════
# zabbix_sender — Batch Trapper Integration
# ══════════════════════════════════════════════════════════════════════

def send_to_zabbix_batch(hostname, send_data, server_ip, port=10051, dry_run=True):
    """
    Send multiple values to Zabbix trapper items via zabbix_sender (batch mode).

    Uses ``-i`` (input file) for efficiency — single subprocess call.

    Parameters
    ----------
    hostname : str
        Zabbix host name
    send_data : list of (item_key, value) tuples
    server_ip : str
        Zabbix server/proxy IP
    port : int
        Zabbix trapper port (default 10051)
    dry_run : bool
        If True, log the payload but don't execute zabbix_sender

    Returns
    -------
    dict with 'success', 'message', 'items_sent'
    """
    if dry_run:
        print(f"  [DRY RUN] zabbix_sender → {server_ip}:{port} (host={hostname}):")
        for key, value in send_data:
            print(f"    {key} = {value}")
        return {'success': True, 'message': 'Dry run — not sent', 'items_sent': len(send_data)}

    # Build batch input file
    # Format per line: "<hostname>" <key> <clock> <value>
    clock = int(time.time())
    lines = []
    for key, value in send_data:
        safe_val = str(value)
        lines.append(f'"{hostname}" {key} {clock} {safe_val}')

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.txt', prefix='zbx_ai_', delete=False
        ) as tmp:
            tmp.write('\n'.join(lines) + '\n')
            tmp_path = tmp.name

        cmd = [
            'zabbix_sender',
            '-z', server_ip,
            '-p', str(port),
            '-T',              # timestamps are present in the input file
            '-i', tmp_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)

        return {
            'success': result.returncode == 0,
            'message': result.stdout.strip() or result.stderr.strip(),
            'returncode': result.returncode,
            'items_sent': len(send_data),
        }
    except FileNotFoundError:
        return {
            'success': False,
            'message': 'zabbix_sender not found — install zabbix-sender package',
        }
    except subprocess.TimeoutExpired:
        return {
            'success': False,
            'message': 'zabbix_sender timed out (15 s)',
        }
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
