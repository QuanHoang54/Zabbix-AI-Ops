#!/usr/bin/env python3
"""
Multi-attack live data capture for offline training.

Runs three attack simulators **sequentially per phase**, but each
phase fans out **in parallel across one or more target hosts**, while
continuously polling Zabbix history for every monitored host. Every
sample row is labeled with the current phase (`normal` | `brute_force`
| `ddos` | `sqli`) so the resulting CSVs are immediately usable for
supervised XGBoost re-training.

Phases per attack (defaults — tune via flags):

    warmup    180s   label=normal       (no attack running)
    attack    480s   label=<attack>     (attacker launched on primary)
    cooldown  120s   label=normal       (let counters drain)

Total per attack ≈ 13 min.  Three attacks ≈ 40 min.

Outputs (under data/captured/<run_ts>/):
    <hostname>_all.csv          — every polled row, with attack_label
    <hostname>_<attack>.csv     — slice for a single attack window
    summary.json                — phase timeline + row counts
    orchestrator.log            — phase + attack subprocess logs

Usage:
    python capture_attack_data.py
    python capture_attack_data.py --warmup 60 --attack 180 --cooldown 60   # quick demo
    python capture_attack_data.py --attacks brute_force ddos               # subset
    python capture_attack_data.py --smoke                                  # 30s phases
"""

from __future__ import annotations

import argparse
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Users" / "tonydinh" / "src"))

from src.middleware.config import (
    ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD,
    ZABBIX_HOSTNAMES,
)
from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS

# ── Defaults ────────────────────────────────────────────────────────
SSH_USER       = 'quanhn'
SSH_PASS       = 'quan0709@'
SQLI_PAYLOADS  = PROJECT_ROOT / 'data' / 'sqli_payloads.txt'

# Per-target connection map. Add/override via CLI: --target name=ip[,http_base]
TARGETS: dict[str, dict[str, str]] = {
    'Ubuntu-quannh':  {'ip': '192.168.10.20', 'http': 'http://192.168.10.20/'},
    'Ubuntu-quannh4': {'ip': '172.16.10.10', 'http': 'http://172.16.10.10/'},
}


def build_attack_cmd(attack: str, target: dict[str, str], duration: int) -> list[str]:
    """Construct the simulator command line for one (attack, target) pair."""
    if attack == 'brute_force':
        return [
            sys.executable, '-u', str(PROJECT_ROOT / 'simulate_brute_force.py'),
            '--target', target['ip'],
            '--ssh-user', SSH_USER, '--ssh-pass', SSH_PASS,
            '--rate', '80',
            '--duration', str(duration),
        ]
    if attack == 'ddos':
        return [
            sys.executable, '-u', str(PROJECT_ROOT / 'simulate_ddos.py'),
            '--target', target['ip'],
            '--ssh-user', SSH_USER, '--ssh-pass', SSH_PASS,
            '--bursts-per-cycle', '200',
            '--duration', str(duration),
        ]
    if attack == 'sqli':
        cmd = [
            sys.executable, '-u', str(PROJECT_ROOT / 'simulate_sqli.py'),
            '--target', target['http'],
            '--target-host', target['ip'],
            '--ssh-pass', SSH_PASS,
            '--rate', '5',
            '--duration', str(duration),
        ]
        if SQLI_PAYLOADS.exists():
            cmd.extend(['--payload-file', str(SQLI_PAYLOADS)])
        return cmd
    raise ValueError(f'unknown attack: {attack}')


ATTACK_NAMES = ('brute_force', 'ddos', 'sqli')

POLL_INTERVAL_S = 60     # match Zabbix raw-key sampling cadence
FETCH_MINUTES   = 3      # pull last 3 min each poll, dedup on ts


# ── Capture worker ──────────────────────────────────────────────────
class HostCapture(threading.Thread):
    """Polls Zabbix history for one host and appends rows to a CSV."""

    def __init__(self, hostname: str, out_dir: Path, get_label, log_fn):
        super().__init__(daemon=True, name=f'cap-{hostname}')
        self.hostname  = hostname
        self.out_dir   = out_dir
        self.get_label = get_label
        self.log       = log_fn
        self.stop_evt  = threading.Event()
        self.csv_path  = out_dir / f'{hostname}_all.csv'
        self._seen_ts  = set()
        self._rows     = []        # buffered, flushed each poll
        self._error_streak = 0
        # Locked column schema. Set on first flush, then every subsequent
        # batch is reindexed to this exact order so values can never land
        # under the wrong header (Zabbix may return items in a different
        # order between polls — that previously caused per-row column
        # misalignment in the captured CSVs).
        self._schema: list[str] | None = None

    def run(self):
        zapi = ZabbixAPIClient(ZABBIX_SERVER_URL, ZABBIX_API_USER, ZABBIX_API_PASSWORD)
        try:
            zapi.login()
        except Exception as e:
            self.log(f'[capture/{self.hostname}] FATAL login: {e}')
            return

        self.log(f'[capture/{self.hostname}] started → {self.csv_path}')
        while not self.stop_evt.is_set():
            try:
                df = zapi.fetch_latest_metrics(
                    self.hostname, ZABBIX_MONITOR_ITEM_KEYS, minutes=FETCH_MINUTES,
                )
                self._error_streak = 0
                self._ingest(df)
            except Exception as e:
                self._error_streak += 1
                self.log(f'[capture/{self.hostname}] poll error #{self._error_streak}: {e}')
                if self._error_streak >= 5:
                    self.log(f'[capture/{self.hostname}] too many errors, retry login')
                    try:
                        zapi.logout(); zapi.login()
                        self._error_streak = 0
                    except Exception as e2:
                        self.log(f'[capture/{self.hostname}] re-login failed: {e2}')
            # wait, but stay responsive to stop
            self.stop_evt.wait(POLL_INTERVAL_S)

        # Final flush
        self._flush()
        try: zapi.logout()
        except Exception: pass
        self.log(f'[capture/{self.hostname}] stopped — total rows={len(self._seen_ts)}')

    def _ingest(self, df: pd.DataFrame):
        if df is None or df.empty:
            return
        label = self.get_label()
        new_rows = []
        for _, r in df.iterrows():
            ts = r['ts']
            ts_key = ts.isoformat() if hasattr(ts, 'isoformat') else str(ts)
            if ts_key in self._seen_ts:
                continue
            self._seen_ts.add(ts_key)
            row = r.to_dict()
            row['attack_label'] = label
            row['captured_at']  = datetime.now().isoformat(timespec='seconds')
            new_rows.append(row)
        if new_rows:
            self._rows.extend(new_rows)
            self._flush()
            self.log(f'[capture/{self.hostname}] +{len(new_rows)} rows '
                     f'(label={label}, total={len(self._seen_ts)})')

    def _flush(self):
        if not self._rows:
            return
        df = pd.DataFrame(self._rows)
        if self._schema is None:
            # First batch: build & lock the canonical column order.
            metric_cols = sorted(
                c for c in df.columns
                if c not in ('ts', 'attack_label', 'captured_at')
            )
            self._schema = ['ts'] + metric_cols + ['attack_label', 'captured_at']
            self.log(f'[capture/{self.hostname}] schema locked '
                     f'({len(self._schema)} cols)')
        # Add any columns the new batch is missing (NaN), drop unknown extras.
        for c in self._schema:
            if c not in df.columns:
                df[c] = pd.NA
        extras = [c for c in df.columns if c not in self._schema]
        if extras:
            self.log(f'[capture/{self.hostname}] WARN dropping unknown cols '
                     f'from this batch: {extras}')
        # Reindex to the locked schema — this guarantees value/header alignment.
        df = df.reindex(columns=self._schema)
        write_header = not self.csv_path.exists()
        df.to_csv(self.csv_path, mode='a', index=False, header=write_header)
        self._rows.clear()

    def stop(self):
        self.stop_evt.set()


# ── Orchestrator ────────────────────────────────────────────────────
class Orchestrator:
    def __init__(self, args):
        self.args     = args
        self.run_ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.out_dir  = PROJECT_ROOT / 'data' / 'captured' / self.run_ts
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / 'orchestrator.log'
        self._log_fp  = open(self.log_path, 'w', buffering=1)
        self._lock    = threading.Lock()
        self._label   = 'normal'
        self.timeline = []        # list of (phase, attack, t_start, t_end)
        self.captures: list[HostCapture] = []

    # logging
    def log(self, msg: str):
        line = f'[{datetime.now().strftime("%H:%M:%S")}] {msg}'
        with self._lock:
            print(line, flush=True)
            self._log_fp.write(line + '\n')

    def label(self) -> str:
        return self._label

    def set_label(self, lbl: str, phase: str, attack: str | None):
        self._label = lbl
        self.log(f'──── phase={phase} label={lbl} attack={attack or "-"} ────')

    # ── Run attack subprocess(es) for `duration` seconds, in parallel ──
    def run_attack(self, attack: str, duration: int) -> dict[str, int]:
        """
        Launch the simulator once per target in parallel. Returns a
        {target_hostname: exit_code} map. We block until ALL targets
        finish (or hit the timeout) so the phase boundary is clean.
        """
        procs: list[tuple[str, subprocess.Popen, "io.TextIOWrapper"]] = []
        for tname in self.args.targets:
            target = TARGETS[tname]
            cmd = build_attack_cmd(attack, target, duration)
            log_path = self.out_dir / f'attack_{attack}_{tname}.log'
            self.log(f'[attack/{attack}/{tname}] launching: {" ".join(cmd)}')
            self.log(f'[attack/{attack}/{tname}] subprocess log → {log_path}')
            try:
                lf = open(log_path, 'w', buffering=1)
                p = subprocess.Popen(
                    cmd, stdout=lf, stderr=subprocess.STDOUT,
                    cwd=str(PROJECT_ROOT),
                    preexec_fn=os.setsid,
                )
                procs.append((tname, p, lf))
            except FileNotFoundError as e:
                self.log(f'[attack/{attack}/{tname}] FAILED to launch: {e}')

        # Wait for all subprocesses to finish (cap at duration + 60s)
        rcs: dict[str, int] = {}
        deadline = time.time() + duration + 60
        for tname, p, lf in procs:
            try:
                remaining = max(1.0, deadline - time.time())
                rc = p.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                self.log(f'[attack/{attack}/{tname}] timeout — killing process group')
                try: os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                try: rc = p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try: os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    rc = -9
            finally:
                lf.close()
            self.log(f'[attack/{attack}/{tname}] exit={rc}')
            rcs[tname] = rc
        return rcs

    # ── Phase helpers ─────────────────────────────────────────────
    def hold(self, seconds: int, phase: str, label: str, attack: str | None):
        self.set_label(label, phase, attack)
        t_start = datetime.now().isoformat(timespec='seconds')
        time.sleep(seconds)
        t_end = datetime.now().isoformat(timespec='seconds')
        self.timeline.append({'phase': phase, 'attack': attack,
                              'label': label, 'start': t_start, 'end': t_end,
                              'seconds': seconds})

    def attack_phase(self, attack: str, duration: int):
        # set label first so any rows fetched mid-attack are labeled correctly
        self.set_label(attack, 'attack', attack)
        t_start_wall = time.time()
        t_start = datetime.now().isoformat(timespec='seconds')
        rcs = self.run_attack(attack, duration)
        # Defensive: if the simulator(s) exited early (e.g., target unreachable,
        # `ab` errored in <1s), keep the attack label active for the full
        # window so the 60s Zabbix poll lands at least one labelled row.
        elapsed = time.time() - t_start_wall
        remaining = duration - elapsed
        if remaining > 5:
            self.log(f'[attack/{attack}] subprocess(es) finished early '
                     f'({elapsed:.1f}s of {duration}s) — holding label for '
                     f'{remaining:.1f}s more so the capture window is honored')
            time.sleep(remaining)
        t_end = datetime.now().isoformat(timespec='seconds')
        self.timeline.append({'phase': 'attack', 'attack': attack,
                              'label': attack, 'start': t_start, 'end': t_end,
                              'seconds': duration, 'targets': self.args.targets,
                              'exit_codes': rcs})

    # ── Per-attack slicing after run ──────────────────────────────
    def slice_per_attack(self):
        for cap in self.captures:
            if not cap.csv_path.exists():
                continue
            df = pd.read_csv(cap.csv_path)
            for attack in self.args.attacks:
                sub = df[df['attack_label'] == attack]
                if sub.empty:
                    continue
                p = self.out_dir / f'{cap.hostname}_{attack}.csv'
                sub.to_csv(p, index=False)
                self.log(f'[slice] {cap.hostname}/{attack}: {len(sub)} rows → {p.name}')

    # ── Main run ──────────────────────────────────────────────────
    def run(self) -> int:
        self.log(f'==== capture run {self.run_ts} ====')
        self.log(f'out_dir = {self.out_dir}')
        self.log(f'capture hosts = {ZABBIX_HOSTNAMES}')
        self.log(f'attack targets = {self.args.targets}')
        self.log(f'attacks = {self.args.attacks}')
        self.log(f'phases  = warmup={self.args.warmup}s '
                 f'attack={self.args.attack}s cooldown={self.args.cooldown}s')

        # start capture threads — one per host
        for h in ZABBIX_HOSTNAMES:
            cap = HostCapture(h, self.out_dir, self.label, self.log)
            cap.start()
            self.captures.append(cap)

        # initial settle so first poll lands while label=normal
        time.sleep(5)

        try:
            for attack in self.args.attacks:
                self.hold(self.args.warmup, 'warmup', 'normal', attack)
                self.attack_phase(attack, self.args.attack)
                self.hold(self.args.cooldown, 'cooldown', 'normal', attack)
        except KeyboardInterrupt:
            self.log('!! interrupted — stopping captures')
        finally:
            # ensure final poll picks up cooldown rows
            time.sleep(POLL_INTERVAL_S + 5)
            for cap in self.captures:
                cap.stop()
            for cap in self.captures:
                cap.join(timeout=10)
            self.slice_per_attack()
            (self.out_dir / 'summary.json').write_text(
                json.dumps({
                    'run_ts': self.run_ts,
                    'capture_hosts': ZABBIX_HOSTNAMES,
                    'attack_targets': self.args.targets,
                    'attacks': self.args.attacks,
                    'phases': {
                        'warmup': self.args.warmup,
                        'attack': self.args.attack,
                        'cooldown': self.args.cooldown,
                    },
                    'timeline': self.timeline,
                    'csvs': [str(c.csv_path.relative_to(PROJECT_ROOT))
                             for c in self.captures if c.csv_path.exists()],
                }, indent=2)
            )
            self.log(f'==== done — outputs in {self.out_dir} ====')
            self._log_fp.close()
        return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--attacks', nargs='+',
                   choices=list(ATTACK_NAMES),
                   default=list(ATTACK_NAMES))
    p.add_argument('--targets', nargs='+',
                   default=list(TARGETS.keys()),
                   help=f'Hostnames to attack in parallel each phase. '
                        f'Known: {list(TARGETS.keys())}. Override IPs by editing '
                        f'TARGETS in this file.')
    p.add_argument('--warmup',   type=int, default=180)
    p.add_argument('--attack',   type=int, default=480)
    p.add_argument('--cooldown', type=int, default=120)
    p.add_argument('--smoke', action='store_true',
                   help='Override phase durations to 30s each for a quick dry run.')
    args = p.parse_args()

    unknown = [t for t in args.targets if t not in TARGETS]
    if unknown:
        p.error(f'unknown target(s): {unknown}. Known: {list(TARGETS.keys())}')

    if args.smoke:
        args.warmup = args.attack = args.cooldown = 30

    return Orchestrator(args).run()


if __name__ == '__main__':
    sys.exit(main())
