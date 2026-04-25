"""
SSH brute-force attack simulator (mode B — log injection).

Mimics the on-host signal of:
    hydra -l quanhn -P /usr/share/wordlists/rockyou.txt ssh://<target> -t 4

Instead of opening real SSH connections (which would either succeed/fail with
real network noise or be rate-limited by sshd MaxStartups), we directly write
"Failed password" syslog lines into /var/log/auth.log on the target VM.  The
deployed UserParameter `/usr/local/bin/auth_fail_count.py` reads them with a
60-second rolling window, exposes them via Zabbix item `auth.fail.count`, and
the middleware feeds that into the LSTM autoencoder + XGBoost classifier.

Why this is valid for the demo:
  * The model only sees the metric (auth_fail_count), not the network packets.
  * Lines are time-stamped with `date '+%b %e %H:%M:%S'` so the counter's
    timestamp filter accepts them as "current".
  * Source IPs and ports are rotated so the lines look like a real distributed
    or rotating-source attack, not obvious test fixtures.

Usage:
    python simulate_brute_force.py --target 192.168.10.20 \\
        --user quanhn --pass 'quan0709@' \\
        --rate 80 --duration 180

Defaults match the project's Ubuntu-quannh host and the "Medium burst"
profile (80 fails/minute, 3 minutes — covers ~3 Zabbix scrapes).
"""

from __future__ import annotations

import argparse
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

# ── Wordlist sample (just for the visible "tried password" message) ────
# We don't actually need the real password — auth.log doesn't print it —
# but having the script *think* it picked a word from rockyou keeps the
# demo narrative honest. We embed a tiny built-in fallback so the script
# works even when /usr/share/wordlists/rockyou.txt is absent.
ROCKYOU_PATH = Path('/usr/share/wordlists/rockyou.txt')
FALLBACK_WORDS = [
    '123456', 'password', '12345678', 'qwerty', 'abc123', 'monkey',
    'letmein', 'dragon', 'iloveyou', 'admin', 'welcome', 'login',
    'master', 'hello', 'freedom', 'whatever', 'sunshine', 'princess',
    'football', 'jesus', 'michael', 'ninja', 'mustang', 'shadow',
]


def load_wordlist(n: int = 5000) -> list[str]:
    """Return up to *n* candidate passwords (real rockyou if available)."""
    if ROCKYOU_PATH.exists():
        try:
            with ROCKYOU_PATH.open('r', encoding='latin-1') as f:
                words = [w.strip() for w in f.read().splitlines() if w.strip()]
            random.shuffle(words)
            return words[:n]
        except OSError:
            pass
    return FALLBACK_WORDS * (n // len(FALLBACK_WORDS) + 1)


# Plausible attacker source IPs (mix of public ranges, no RFC1918) ──────
# These show up in auth.log so the demo reviewer can clearly see they
# are "from the internet" and not from the local LAN.
ATTACKER_IPS = [
    '45.227.255.190', '193.32.162.157', '218.92.0.45', '61.177.172.140',
    '141.98.10.91', '92.118.39.55', '167.172.76.122', '51.91.120.5',
    '103.97.3.92', '185.156.73.42', '212.70.149.23', '194.165.16.78',
]


def build_remote_command(user: str, attacker_ip: str, port: int, sudo_pw: str) -> str:
    """
    Bash one-liner executed on the target via SSH.

    Writes one syslog-formatted "Failed password" line.  Uses
    `sudo -S -p "" sh -c '...'` because /var/log/auth.log is `syslog:adm`
    0640 — a regular user can't append directly. The sudo password is fed
    on stdin (silenced prompt) so the remote shell needs no TTY.
    """
    # The ssh2 / port tail mirrors what real sshd writes for a failed
    # password attempt — the on-host counter only matches "Failed password"
    # but a realistic line helps reviewers tailing the log.
    payload = (
        f'L="$(date \'+%b %e %H:%M:%S\') $(hostname) sshd[$$]: '
        f'Failed password for {user} from {attacker_ip} port {port} ssh2"; '
        f'echo {shlex.quote(sudo_pw)} | '
        f'sudo -S -p "" sh -c "echo \\"$L\\" >> /var/log/auth.log"'
    )
    return payload


def open_ssh_master(target: str, ssh_user: str, ssh_pass: str, ctrl: str) -> subprocess.Popen:
    """
    Open a long-lived SSH master connection (ControlMaster) so subsequent
    injections piggy-back on the same TCP/auth session — much faster than
    re-handshaking once per line.
    """
    cmd = [
        'sshpass', '-p', ssh_pass, 'ssh',
        '-o', 'StrictHostKeyChecking=no',
        '-o', 'UserKnownHostsFile=/dev/null',
        '-o', 'LogLevel=ERROR',
        '-o', f'ControlPath={ctrl}',
        '-o', 'ControlMaster=yes',
        '-o', 'ControlPersist=300',
        '-N',  # no remote command, just hold the connection
        f'{ssh_user}@{target}',
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def inject_one(target: str, ssh_user: str, ssh_pass: str, ctrl: str,
               user: str, attacker_ip: str, port: int) -> bool:
    """Run one injection over the existing SSH master. Returns True on rc=0."""
    remote = build_remote_command(user, attacker_ip, port, ssh_pass)
    cmd = [
        'ssh',
        '-o', f'ControlPath={ctrl}',
        f'{ssh_user}@{target}',
        remote,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=10)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def query_remote_counter(target: str, ssh_user: str, ssh_pass: str, ctrl: str) -> int:
    """Ask the target what the auth.fail.count UserParameter currently reports."""
    cmd = [
        'ssh',
        '-o', f'ControlPath={ctrl}',
        f'{ssh_user}@{target}',
        '/usr/local/bin/auth_fail_count.py',
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return int(r.stdout.strip() or 0)
    except (subprocess.TimeoutExpired, ValueError):
        return -1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--target', default='192.168.10.20',
                   help='Target VM (the monitored Zabbix host).')
    p.add_argument('--ssh-user', default='quanhn')
    p.add_argument('--ssh-pass', default='quan0709@')
    p.add_argument('--user', default='quanhn',
                   help='Username that the (fake) attacker is brute-forcing.')
    p.add_argument('--rate', type=int, default=80,
                   help='Failed-password lines per minute (training "big_spike" '
                        'band is 20-80; ramp to 100+ for Disaster).')
    p.add_argument('--duration', type=int, default=180,
                   help='Total burst length in seconds (default 3 min ≈ 3 scrapes).')
    p.add_argument('--smoke', action='store_true',
                   help='Inject 5 lines, query counter, exit. No sustained burst.')
    args = p.parse_args()

    interval = 60.0 / max(1, args.rate)
    total_lines = int(args.rate * args.duration / 60)
    if args.smoke:
        total_lines = 5

    print(f"[setup] target={args.target} user={args.user} "
          f"rate={args.rate}/min duration={args.duration}s "
          f"→ planning {total_lines} injections (~1 every {interval:.2f}s)")
    print("[setup] loading wordlist...", end=' ', flush=True)
    words = load_wordlist(n=max(total_lines, 100))
    print(f"{len(words)} candidates loaded")

    ctrl = f"/tmp/.ssh-brute-{int(time.time())}"
    print(f"[setup] opening SSH master → {args.target} (ctrl={ctrl})")
    master = open_ssh_master(args.target, args.ssh_user, args.ssh_pass, ctrl)
    time.sleep(2.0)  # let master establish

    # Sanity check: counter should be reachable and start near 0.
    baseline = query_remote_counter(args.target, args.ssh_user, args.ssh_pass, ctrl)
    print(f"[setup] baseline auth.fail.count on target = {baseline}")
    if baseline < 0:
        print("[error] cannot reach remote counter — aborting", file=sys.stderr)
        master.terminate()
        return 2

    sent = 0
    t_start = time.time()
    next_status = t_start + 15.0
    try:
        for i in range(total_lines):
            ip = random.choice(ATTACKER_IPS)
            port = random.randint(35000, 60000)
            ok = inject_one(args.target, args.ssh_user, args.ssh_pass, ctrl,
                            args.user, ip, port)
            if ok:
                sent += 1
            else:
                print(f"[warn] inject #{i+1} failed (continuing)")

            now = time.time()
            if now >= next_status:
                live = query_remote_counter(args.target, args.ssh_user, args.ssh_pass, ctrl)
                elapsed = now - t_start
                rate = sent / elapsed * 60 if elapsed else 0
                print(f"[status] +{elapsed:5.1f}s  sent={sent:4d}  "
                      f"effective_rate={rate:5.1f}/min  "
                      f"counter_now={live}")
                next_status = now + 15.0

            # Pace to target rate (account for SSH RTT already consumed).
            sleep_for = max(0.0, interval - (time.time() - now))
            if sleep_for > 0:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\n[abort] stopped by user")
    finally:
        elapsed = time.time() - t_start
        final = query_remote_counter(args.target, args.ssh_user, args.ssh_pass, ctrl)
        print(f"\n[done] sent={sent} in {elapsed:.1f}s "
              f"(actual_rate={sent/elapsed*60:.1f}/min)  "
              f"final_counter={final}")
        # Tear down the SSH master so we don't leak a connection.
        subprocess.run(['ssh', '-o', f'ControlPath={ctrl}', '-O', 'exit',
                        f'{args.ssh_user}@{args.target}'],
                       capture_output=True)
        master.terminate()

    return 0


if __name__ == '__main__':
    sys.exit(main())
