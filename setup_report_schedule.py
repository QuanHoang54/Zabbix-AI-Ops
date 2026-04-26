#!/usr/bin/env python3
"""
ZabbixAIOps - Report Schedule Helper
=====================================

Prints (and optionally installs) cron entries that run ``generate_report.py``
on two cadences:

  * 1x per day  - daily report covering the previous 24h
  * every N h   - short-window report covering the last N hours (adjustable)

The script never edits crontab without ``--apply``. It is safe to run repeatedly:
``--apply`` removes the previous AIOps lines (tagged with a marker) before
re-installing the updated ones.

Usage
-----
  # Print the cron lines that would be installed (default: daily 07:00 UTC,
  # short window every 2h)
  python setup_report_schedule.py

  # Custom cadence: short report every 1h, daily at 06:30
  python setup_report_schedule.py --short-every 1 --daily-at 06:30

  # Install into the current user's crontab
  python setup_report_schedule.py --apply

  # Remove the AIOps cron lines
  python setup_report_schedule.py --remove --apply
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MARKER = "# >>> ZabbixAIOps report schedule >>>"
END_MARKER = "# <<< ZabbixAIOps report schedule <<<"


def _python_exe() -> str:
    venv_py = PROJECT_ROOT / ".venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable or "python3"


def _build_lines(*, short_every: int, daily_at: str, hours: float,
                 send_email: bool) -> list[str]:
    py = _python_exe()
    script = PROJECT_ROOT / "generate_report.py"
    cd = f"cd {PROJECT_ROOT}"
    email_flag = " --email" if send_email else ""
    log_dir = PROJECT_ROOT / "logs" / "reports"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Daily at HH:MM
    try:
        hh, mm = daily_at.split(":")
        hh, mm = int(hh), int(mm)
    except (ValueError, TypeError):
        raise SystemExit(f"--daily-at must be HH:MM, got {daily_at!r}")

    daily_cron = (
        f"{mm} {hh} * * * {cd} && {py} {script} --kind daily{email_flag} "
        f">> {log_dir}/daily.log 2>&1"
    )
    short_cron = (
        f"0 */{short_every} * * * {cd} && {py} {script} --kind short "
        f"--hours {hours}{email_flag} >> {log_dir}/short.log 2>&1"
    )
    return [MARKER, daily_cron, short_cron, END_MARKER]


def _read_crontab() -> str:
    if not shutil.which("crontab"):
        raise SystemExit("crontab not found in PATH (install cron or use systemd timers)")
    res = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    if res.returncode != 0 and "no crontab" not in (res.stderr or "").lower():
        # treat 'no crontab for user' as empty
        if res.stderr and "no crontab" not in res.stderr.lower():
            raise SystemExit(f"crontab -l failed: {res.stderr.strip()}")
    return res.stdout or ""


def _strip_existing(crontab: str) -> str:
    if MARKER not in crontab:
        return crontab.rstrip() + ("\n" if crontab and not crontab.endswith("\n") else "")
    out_lines = []
    skipping = False
    for line in crontab.splitlines():
        if line.strip() == MARKER:
            skipping = True
            continue
        if line.strip() == END_MARKER:
            skipping = False
            continue
        if not skipping:
            out_lines.append(line)
    text = "\n".join(out_lines).rstrip()
    return text + ("\n" if text else "")


def _write_crontab(text: str) -> None:
    proc = subprocess.run(["crontab", "-"], input=text, text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"crontab install failed: {proc.stderr.strip()}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Install AIOps report cron schedule")
    ap.add_argument("--short-every", type=int, default=2,
                    help="Run short report every N hours (default 2; cron uses */N)")
    ap.add_argument("--hours", type=float, default=2.0,
                    help="Window length for short report (default 2.0)")
    ap.add_argument("--daily-at", default="07:00",
                    help="Daily report time HH:MM (default 07:00)")
    ap.add_argument("--no-email", action="store_true",
                    help="Do not send email; only save to disk")
    ap.add_argument("--apply", action="store_true",
                    help="Install into crontab (otherwise just prints)")
    ap.add_argument("--remove", action="store_true",
                    help="Remove the AIOps lines instead of installing")
    args = ap.parse_args(argv)

    if args.short_every < 1 or args.short_every > 23:
        raise SystemExit("--short-every must be between 1 and 23")

    if args.remove:
        if not args.apply:
            print("[dry-run] would strip the AIOps schedule from crontab "
                  "(use --apply to actually remove)")
            return 0
        cur = _read_crontab()
        new = _strip_existing(cur)
        _write_crontab(new)
        print("[ok] removed AIOps cron schedule")
        return 0

    lines = _build_lines(
        short_every=args.short_every,
        daily_at=args.daily_at,
        hours=args.hours,
        send_email=not args.no_email,
    )
    block = "\n".join(lines) + "\n"

    print("Cron block to install:\n")
    print(block)

    if not args.apply:
        print("Re-run with --apply to install. To remove later: --remove --apply")
        return 0

    cur = _read_crontab()
    stripped = _strip_existing(cur)
    new = stripped + block
    _write_crontab(new)
    print("[ok] installed AIOps cron schedule")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
