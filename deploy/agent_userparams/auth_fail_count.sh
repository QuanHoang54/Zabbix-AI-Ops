#!/bin/bash
# auth_fail_count.sh
# ===================
# Passive Zabbix UserParameter: number of "Failed password" lines in
# /var/log/auth.log written within the last 60 seconds. Used as the
# `auth_fail_count` feature for brute-force detection.
#
# Output: single integer on stdout. On any error, prints 0.

set -u

LOG="${AUTH_LOG_PATH:-/var/log/auth.log}"
WINDOW_SECS="${AUTH_LOG_WINDOW:-60}"

if [[ ! -r "$LOG" ]]; then
    echo 0
    exit 0
fi

# Tail the last ~256 KB to keep cost bounded on rotated logs.
SINCE_EPOCH=$(date -d "@$(( $(date +%s) - WINDOW_SECS ))" '+%s')

awk -v since="$SINCE_EPOCH" '
  /Failed password/ {
    # auth.log timestamps come in two flavors:
    #   1) classic syslog:  "Apr 25 13:22:15 host sshd[..."
    #   2) journald RFC3339:"2026-04-25T13:22:15.123456+07:00 host sshd[..."
    line_ts = 0
    if (match($0, /^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}/)) {
        # RFC3339
        cmd = "date -d \"" substr($0, RSTART, RLENGTH) "\" +%s"
        cmd | getline line_ts
        close(cmd)
    } else {
        # classic syslog — combine year (assume current) + first 3 fields
        cmd = "date -d \"" $1 " " $2 " " $3 "\" +%s"
        cmd | getline line_ts
        close(cmd)
    }
    if (line_ts + 0 >= since) c++
  }
  END { print c+0 }
' <(tail -c 262144 "$LOG") 2>/dev/null || echo 0
