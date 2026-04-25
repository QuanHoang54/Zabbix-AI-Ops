#!/usr/bin/env python3
"""
apache_log_count.py
====================
Passive Zabbix UserParameter helper that emits per-60s counts from the
Apache vhost access log. Replaces the agent's built-in ``log.count[]``
which requires active-mode (blocked by the DMZ firewall on our test
host).

Usage (called by zabbix-agent via UserParameter):
    apache_log_count.py sqli      ->  count of SQLi-pattern lines
    apache_log_count.py 4xx       ->  count of HTTP 4xx responses
    apache_log_count.py 5xx       ->  count of HTTP 5xx responses
    apache_log_count.py req_rate  ->  total request count (used as rate/min)

Reads only the tail of the log file written in the last WINDOW_SECS
seconds, so cost stays O(60s of traffic) regardless of log size.

Output: a single integer on stdout (Zabbix item value_type=Numeric unsigned).
On any error, prints 0 and exits 0 so the item never goes UNSUPPORTED.
"""
from __future__ import annotations

import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone

LOG_PATH    = os.environ.get('APACHE_LOG_PATH',
                             '/var/log/apache2/other_vhosts_access.log')
WINDOW_SECS = int(os.environ.get('APACHE_LOG_WINDOW', '60'))
TAIL_BYTES  = int(os.environ.get('APACHE_LOG_TAIL_BYTES', str(2 * 1024 * 1024)))

# Same regex committed in setup_apache_log_items.py / seed_new_features.py.
# Case-insensitive. Matches the URL-decoded AND percent-encoded forms of the
# common SQLi tokens: union, select, 0x..., --, /*, xp_, sleep(, benchmark(,
# or 1=1, %27 (single quote), %22 (double quote).
SQLI_REGEX = re.compile(
    r"(?i)(union|select|0x|--|/\*|xp_|sleep\(|benchmark\(|or\s*1\s*=\s*1|%27|%22)"
)
# Apache combined log: ... "GET /path HTTP/1.1" 200 1234 ...
STATUS_REGEX = re.compile(r'"\s\d{3}\s')

# Apache combined-log timestamp:  [25/Apr/2026:13:22:15 +0700]
TS_REGEX = re.compile(r'\[(\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2})\s([+-]\d{4})\]')


def _parse_apache_ts(line: str) -> float | None:
    m = TS_REGEX.search(line)
    if not m:
        return None
    try:
        ts = datetime.strptime(m.group(1), '%d/%b/%Y:%H:%M:%S')
        # Apply timezone offset
        offset = m.group(2)
        sign = 1 if offset[0] == '+' else -1
        hh = int(offset[1:3]); mm = int(offset[3:5])
        ts = ts.replace(tzinfo=timezone(sign * timedelta(hours=hh, minutes=mm)))
        return ts.timestamp()
    except Exception:
        return None


def _read_recent_lines(path: str, window_secs: int) -> list[str]:
    """Return log lines whose Apache timestamp is within the last window_secs."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return []
    cutoff = time.time() - window_secs

    with open(path, 'rb') as f:
        if size > TAIL_BYTES:
            f.seek(size - TAIL_BYTES)
            f.readline()  # discard partial first line
        raw = f.read().decode('utf-8', errors='replace').splitlines()

    out: list[str] = []
    for line in raw:
        ts = _parse_apache_ts(line)
        if ts is None or ts >= cutoff:
            out.append(line)
    return out


def count_sqli(lines: list[str]) -> int:
    return sum(1 for ln in lines if SQLI_REGEX.search(ln))


def count_status(lines: list[str], code_class: str) -> int:
    """code_class is '4' or '5' for 4xx / 5xx."""
    pat = re.compile(rf'"\s{code_class}\d{{2}}\s')
    return sum(1 for ln in lines if pat.search(ln))


def count_requests(lines: list[str]) -> int:
    """Each non-empty line in the access log is one request."""
    return sum(1 for ln in lines if STATUS_REGEX.search(ln))


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(0)
        return 0
    metric = argv[1].strip().lower()

    try:
        lines = _read_recent_lines(LOG_PATH, WINDOW_SECS)
    except Exception:
        print(0)
        return 0

    try:
        if metric == 'sqli':
            print(count_sqli(lines))
        elif metric == '4xx':
            print(count_status(lines, '4'))
        elif metric == '5xx':
            print(count_status(lines, '5'))
        elif metric in ('req_rate', 'req', 'requests'):
            print(count_requests(lines))
        else:
            print(0)
    except Exception:
        print(0)

    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
