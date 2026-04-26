#!/usr/bin/env python3
"""
ZabbixAIOps — Scheduled Reports Setup (per host)

For every host in ``ZABBIX_HOSTNAMES`` (.env), creates a Zabbix Scheduled
Report bound to that host's AI dashboard ("AIOps — <hostname>") so users can
download a PDF timeline of the AI predictions for that client.

# 1. Verify prerequisites + print server-side install commands
python setup_zabbix_scheduled_reports.py --check

# 2. Dry-run preview (default, no --apply)
python setup_zabbix_scheduled_reports.py

# 3. Create one weekly report per host (idempotent)
python setup_zabbix_scheduled_reports.py --apply

# 4. Override hosts / cadence
python setup_zabbix_scheduled_reports.py --apply --hosts Ubuntu-quannh4 \
    --period 0 --cycle 0 --start-time 25200       # daily, prev day, 07:00

# 5. Tear down
python setup_zabbix_scheduled_reports.py --cleanup --apply

Workflow
--------
  1.  ``--check``      Verify prerequisites on the Zabbix server via API:
                       - Zabbix version >= 5.4 (report.* API exists)
                       - report.get reachable
                       - per-host AI dashboard exists
                       - Admin user has an email media assigned (warn only)
                       Also prints the shell commands to install / start
                       ``zabbix-web-service`` on the Zabbix server (these
                       cannot be probed remotely without SSH credentials).

  2.  ``--apply``      Create one scheduled report per host. Idempotent —
                       existing reports with the target name are skipped.

  3.  ``--cleanup``    Delete the AI scheduled reports created by this script.

Examples
--------
    python setup_zabbix_scheduled_reports.py --check
    python setup_zabbix_scheduled_reports.py --apply
    python setup_zabbix_scheduled_reports.py --apply --hosts Ubuntu-quannh4
    python setup_zabbix_scheduled_reports.py --cleanup --apply
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.middleware.config import (  # noqa: E402
    ZABBIX_API_PASSWORD,
    ZABBIX_API_USER,
    ZABBIX_HOSTNAMES,
    ZABBIX_SERVER_URL,
    dashboard_name as _dashboard_name,
)
from setup_zabbix_dashboard import ZabbixSetup  # noqa: E402

# ── Report defaults (override via CLI) ────────────────────────────
REPORT_NAME_FMT = "AIOps Timeline — {host}"      # one report per host
DEFAULT_PERIOD = 1                                # 0=prev day,1=prev week,2=prev month,3=prev year
DEFAULT_CYCLE = 1                                 # 0=daily,1=weekly,2=monthly,3=yearly
DEFAULT_START_TIME = 6 * 3600                     # 06:00 server-local
DEFAULT_WEEKDAYS = 1                              # bit0=Mon → Mondays (weekly only)
DEFAULT_SUBJECT_FMT = "AIOps weekly anomaly report — {host}"
DEFAULT_MESSAGE = (
    "Attached is the weekly AI anomaly-detection report for {host}.\n"
    "Includes per-host anomaly score, severity timeline, attack types and "
    "confidence over the previous week."
)

# Min Zabbix major.minor that supports report.create
MIN_VERSION = (5, 4)


# ══════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════

def _parse_version(v: str) -> tuple[int, int]:
    parts = v.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return (0, 0)


def _server_version(zapi: ZabbixSetup) -> str:
    return zapi._call("apiinfo.version", [])


def _find_user(zapi: ZabbixSetup, username: str) -> Optional[Dict]:
    """Return user dict (userid + medias) or None."""
    # Zabbix 6.x uses 'username'; older versions used 'alias'.
    for field in ("username", "alias"):
        try:
            users = zapi._call(
                "user.get",
                {"output": ["userid", "username", "alias"],
                 "selectMedias": "extend",
                 "filter": {field: [username]}},
            )
            if users:
                return users[0]
        except RuntimeError:
            continue
    return None


def _find_dashboard(zapi: ZabbixSetup, name: str) -> Optional[Dict]:
    dashes = zapi._call(
        "dashboard.get",
        {"output": ["dashboardid", "name"],
         "search": {"name": name}, "searchByAny": False},
    )
    matches = [d for d in dashes if d["name"] == name]
    return matches[0] if matches else None


def _find_report(zapi: ZabbixSetup, name: str) -> Optional[Dict]:
    reports = zapi._call(
        "report.get",
        {"output": ["reportid", "name"],
         "search": {"name": name}, "searchByAny": False},
    )
    matches = [r for r in reports if r["name"] == name]
    return matches[0] if matches else None


def _has_email_media(user: Dict) -> bool:
    medias = user.get("medias") or []
    return any(m.get("sendto") for m in medias)


# ══════════════════════════════════════════════════════════════════
# Pre-flight check
# ══════════════════════════════════════════════════════════════════

PREREQ_INSTRUCTIONS = """
Server-side prerequisites for Zabbix Scheduled Reports
══════════════════════════════════════════════════════
The Zabbix API cannot install or probe the web-service daemon remotely.
Run the following on the Zabbix server host ({server_host}) once:

  # 1. Install the Chromium-backed report renderer
  sudo apt update
  sudo apt install -y zabbix-web-service

  # 2. Allow the server to reach it (default port 10053)
  sudo systemctl enable --now zabbix-web-service
  sudo ss -tlnp | grep 10053          # confirm it is listening

  # 3. Tell zabbix-server where the renderer lives
  sudo sed -i 's|^# *WebServiceURL=.*|WebServiceURL=http://localhost:10053/report|' \\
      /etc/zabbix/zabbix_server.conf
  sudo systemctl restart zabbix-server

  # 4. Smoke-test the renderer
  curl -s -X POST http://localhost:10053/report \\
       -H 'Content-Type: application/json' \\
       -d '{{"url":"about:blank"}}' -o /tmp/zws.pdf && file /tmp/zws.pdf

  # 5. Frontend URL — Administration → General → Other → Frontend URL:
  #    {frontend_url}
"""


def run_check(setup: ZabbixSetup, hosts: List[str]) -> int:
    print("\n" + "═" * 70)
    print("  Scheduled-Reports Pre-flight Check")
    print("═" * 70)

    # 1. Version
    version = _server_version(setup)
    major_minor = _parse_version(version)
    ok = major_minor >= MIN_VERSION
    print(f"  Zabbix API version: {version}  "
          f"{'[OK]' if ok else f'[FAIL] need >= {MIN_VERSION[0]}.{MIN_VERSION[1]}'}")
    if not ok:
        return 1

    # 2. report.get reachable
    try:
        existing = setup._call("report.get", {"output": ["reportid", "name"]})
        print(f"  report.get reachable: [OK] ({len(existing)} existing report(s))")
    except RuntimeError as e:
        print(f"  report.get reachable: [FAIL] {e}")
        return 1

    # 3. Owner user
    owner = _find_user(setup, ZABBIX_API_USER)
    if not owner:
        print(f"  Owner user '{ZABBIX_API_USER}': [FAIL] not found")
        return 1
    print(f"  Owner user '{ZABBIX_API_USER}' (id={owner['userid']}): [OK]")
    if not _has_email_media(owner):
        print(f"    [WARN] '{ZABBIX_API_USER}' has no email media assigned — "
              "PDF will still be generated and downloadable from Reports → "
              "Scheduled reports, but scheduled email delivery will not occur.")

    # 4. Per-host dashboards
    print(f"\n  Per-host dashboards (one per client):")
    missing = []
    for host in hosts:
        dash_name = _dashboard_name(host)
        dash = _find_dashboard(setup, dash_name)
        if dash:
            print(f"    [OK]   {host}: '{dash_name}' (id={dash['dashboardid']})")
        else:
            print(f"    [MISS] {host}: '{dash_name}' not found "
                  "(run setup_clients.py --apply first)")
            missing.append(host)

    # 5. Server-side instructions (cannot probe remotely)
    server_host = ZABBIX_SERVER_URL.split("//", 1)[-1].split("/", 1)[0]
    print(PREREQ_INSTRUCTIONS.format(
        server_host=server_host,
        frontend_url=ZABBIX_SERVER_URL,
    ))

    if missing:
        print(f"  [FAIL] {len(missing)} host(s) missing dashboards: {missing}")
        return 1
    print("  All API-checkable prerequisites OK.")
    return 0


# ══════════════════════════════════════════════════════════════════
# Create / cleanup
# ══════════════════════════════════════════════════════════════════

def create_one(
    setup: ZabbixSetup,
    *,
    host: str,
    owner_id: str,
    period: int,
    cycle: int,
    start_time: int,
    weekdays: int,
    subject_fmt: str,
    message: str,
    dry_run: bool,
) -> bool:
    name = REPORT_NAME_FMT.format(host=host)
    print(f"\n  ── {host} ── '{name}'")

    existing = _find_report(setup, name)
    if existing:
        print(f"    [SKIP] already exists (id={existing['reportid']})")
        return True

    dash_name = _dashboard_name(host)
    dash = _find_dashboard(setup, dash_name)
    if not dash:
        print(f"    [FAIL] dashboard '{dash_name}' not found — "
              "run `python setup_clients.py --apply` first")
        return False

    params: Dict = {
        "userid": owner_id,
        "name": name,
        "dashboardid": dash["dashboardid"],
        "period": period,
        "cycle": cycle,
        "start_time": start_time,
        "active_since": "",      # always (empty = no lower bound)
        "active_till": "",       # always (empty = no upper bound)
        "subject": subject_fmt.format(host=host),
        "message": message.format(host=host),
        "status": 0,             # enabled
        "users": [{"userid": owner_id, "access_userid": owner_id, "exclude": 0}],
    }
    if cycle == 1:
        params["weekdays"] = weekdays   # required for weekly cycle

    if dry_run:
        print(f"    [DRY] would create report bound to dashboard "
              f"id={dash['dashboardid']} for owner id={owner_id}")
        return True

    result = setup._call("report.create", params)
    rid = result["reportids"][0]
    print(f"    [OK]   created report id={rid}, dashboard id={dash['dashboardid']}")
    return True


def cleanup_one(setup: ZabbixSetup, *, host: str, dry_run: bool) -> bool:
    name = REPORT_NAME_FMT.format(host=host)
    existing = _find_report(setup, name)
    if not existing:
        print(f"  [SKIP] {host}: '{name}' not found")
        return True
    if dry_run:
        print(f"  [DRY] {host}: would delete report id={existing['reportid']}")
        return True
    setup._call("report.delete", [existing["reportid"]])
    print(f"  [DEL] {host}: deleted report id={existing['reportid']}")
    return True


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════

def main() -> int:
    p = argparse.ArgumentParser(
        description="Create per-host Zabbix Scheduled Reports for AI dashboards",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="Verify prerequisites and exit (no changes)")
    mode.add_argument("--cleanup", action="store_true",
                      help="Delete the AI scheduled reports")

    p.add_argument("--apply", action="store_true",
                   help="Actually create/delete (otherwise dry-run preview)")
    p.add_argument("--hosts", default=None,
                   help="Comma-separated host list (overrides ZABBIX_HOSTNAMES)")
    p.add_argument("--owner", default=ZABBIX_API_USER,
                   help=f"Report owner username (default: {ZABBIX_API_USER})")
    p.add_argument("--period", type=int, choices=[0, 1, 2, 3], default=DEFAULT_PERIOD,
                   help="Reporting window: 0=prev day, 1=prev week, 2=prev month, 3=prev year")
    p.add_argument("--cycle", type=int, choices=[0, 1, 2, 3], default=DEFAULT_CYCLE,
                   help="Generation cycle: 0=daily, 1=weekly, 2=monthly, 3=yearly")
    p.add_argument("--start-time", type=int, default=DEFAULT_START_TIME,
                   help="Seconds after midnight at which to generate (default: 21600 = 06:00)")
    p.add_argument("--weekdays", type=int, default=DEFAULT_WEEKDAYS,
                   help="Bitmask (Mon=1,Tue=2,Wed=4,Thu=8,Fri=16,Sat=32,Sun=64) for weekly cycle")
    p.add_argument("--subject", default=DEFAULT_SUBJECT_FMT,
                   help="Email subject template (use {host})")
    p.add_argument("--message", default=DEFAULT_MESSAGE,
                   help="Email message template (use {host})")
    args = p.parse_args()

    hosts: List[str] = (
        [h.strip() for h in args.hosts.split(",") if h.strip()]
        if args.hosts else list(ZABBIX_HOSTNAMES)
    )
    if not hosts:
        print("ERROR: no hosts. Set ZABBIX_HOSTNAMES in .env or pass --hosts")
        return 2

    print("═" * 70)
    print("  ZabbixAIOps — Scheduled Reports Setup")
    print("═" * 70)
    print(f"  Server: {ZABBIX_SERVER_URL}")
    print(f"  Hosts:  [{len(hosts)}] {', '.join(hosts)}")
    if args.check:
        action = "CHECK"
    elif args.cleanup:
        action = "CLEANUP"
    else:
        action = "CREATE"
    print(f"  Mode:   {action} {'(LIVE)' if args.apply else '(DRY RUN)'}")
    print("═" * 70)

    setup = ZabbixSetup(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
    setup.login()
    try:
        if args.check:
            return run_check(setup, hosts)

        if args.cleanup:
            print("\n  Cleanup: deleting AI scheduled reports")
            ok = all(
                cleanup_one(setup, host=h, dry_run=not args.apply)
                for h in hosts
            )
            return 0 if ok else 1

        # CREATE mode — owner lookup needed even for dry-run for clarity
        owner = _find_user(setup, args.owner)
        if not owner:
            print(f"\nERROR: owner user '{args.owner}' not found")
            return 1
        owner_id = owner["userid"]
        if not _has_email_media(owner):
            print(f"\n  [WARN] owner '{args.owner}' has no email media — "
                  "reports will be generated but not emailed. You can still "
                  "download them from Reports → Scheduled reports.")

        print(f"\n  Creating {len(hosts)} report(s) (owner id={owner_id})")
        all_ok = True
        for h in hosts:
            ok = create_one(
                setup, host=h, owner_id=owner_id,
                period=args.period, cycle=args.cycle,
                start_time=args.start_time, weekdays=args.weekdays,
                subject_fmt=args.subject, message=args.message,
                dry_run=not args.apply,
            )
            all_ok = all_ok and ok

        print("\n" + "═" * 70)
        print(f"  Done — {'success' if all_ok else 'completed with errors'}")
        if args.apply and all_ok:
            print(f"  Reports → Scheduled reports: "
                  f"{ZABBIX_SERVER_URL.rstrip('/')}/zabbix.php?action=scheduledreport.list")
        print("═" * 70)
        return 0 if all_ok else 1
    finally:
        setup.logout()


if __name__ == "__main__":
    sys.exit(main())
