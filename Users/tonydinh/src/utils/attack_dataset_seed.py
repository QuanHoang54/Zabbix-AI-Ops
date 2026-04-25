"""
Attack Dataset Seeder v2 — Realistic, spec-aware attack pattern generation.

Produces supervised training data with 10 classes (normal + 9 attack types).
Each attack profile is calibrated against real Zabbix baseline statistics,
respects hardware limits from ``system_specs.json``, and generates data with:

* Cross-feature correlation via Cholesky decomposition (from real data)
* Physical constraints (CPU components sum to ~100 %, rates >= 0, NIC cap)
* Temporal evolution patterns (ramp, spike, oscillating)
* Diurnal baseline drift (time-of-day load variation)
* Burst noise injection (realistic random spikes)
* Intensity scaling (mild / moderate / severe)

Backward-compatible public API
-------------------------------
    from utils.attack_dataset_seed import generate_attack_dataset, ATTACK_TYPES

    ds = generate_attack_dataset(
        samples_per_class=800,
        intensities=['mild', 'moderate', 'severe'],
        window_size=10,
        seed=42,
    )

New optional knobs
------------------
    ds = generate_attack_dataset(
        ...,
        spec_path='utils/system_specs.json',   # hardware config
        csv_path='data/zabbix_10k.csv',         # auto-calibrate baseline
    )
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════

ATTACK_TYPES: List[str] = [
    'normal',
    'cryptominer',
    'ddos_flood',
    'data_exfiltration',
    'ransomware',
    'memory_leak',
    'fork_bomb',
    'brute_force',
    'disk_failure',
    'heavy_transfer',
    'sql_injection',
    'slow_http',
]

# Base 11 features + 6 added by anh Toàn (TCP / process / auth) + 4 Apache-log
# features added for SQL Injection detection. Order matters — must match
# preprocessing.DEFAULT_FEATURE_COLS exactly (LSTM input shape depends on it).
FEATURE_COLS: List[str] = [
    # Base system metrics (11)
    'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
    'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
    'disk_read_rate', 'disk_write_rate', 'net_in_bytes', 'net_out_bytes',
    # Network/process/auth features for DDoS + brute_force (6)
    'tcp_established', 'tcp_syn_recv', 'tcp_time_wait',
    'proc_num', 'ctx_switches', 'auth_fail_count',
    # Apache-log features for SQL Injection (4)
    'http_sqli_pattern_count', 'http_5xx_count',
    'http_4xx_count', 'http_req_rate',
]

_FEAT_IDX: Dict[str, int] = {f: i for i, f in enumerate(FEATURE_COLS)}

# Percentage features clipped to [0, 100]
_PCT_FEATURES = {
    'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
    'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
}

# Count features clipped to [0, large]. Used by _enforce_constraints.
_COUNT_CAPS: Dict[str, float] = {
    # Raised tcp_established cap from 600 → 5000 because slow_http (slowloris,
    # slowhttptest -c 3000) deliberately holds thousands of connections open.
    'tcp_established':        5000.0,
    'tcp_syn_recv':            600.0,
    'tcp_time_wait':          3000.0,
    'proc_num':               1200.0,
    'ctx_switches':          50000.0,
    'auth_fail_count':         200.0,
    'http_sqli_pattern_count': 6000.0,   # sqlmap-style scanners can hit thousands/min
    'http_5xx_count':         2000.0,
    'http_4xx_count':         3000.0,
    'http_req_rate':         10000.0,
}

INTENSITY_SCALES = {'mild': 0.6, 'moderate': 1.0, 'severe': 1.4}

_DEFAULT_SPECS_PATH = Path(__file__).parent / 'system_specs.json'


# ═══════════════════════════════════════════════════════════════════════
# SystemSpec — Adjustable hardware profile
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class SystemSpec:
    """Target system hardware specification.

    Load from JSON::

        spec = SystemSpec.from_json('utils/system_specs.json')

    Or construct with custom values::

        spec = SystemSpec(cpu_cores=8, mem_total_gb=16.0)
    """

    cpu_cores: int = 4
    mem_total_gb: float = 3.78
    swap_total_gb: float = 2.09
    disk_total_gb: float = 50.0
    disk_max_iops: int = 200
    nic_bandwidth_mbps: float = 1000.0
    sampling_interval_sec: int = 60

    @property
    def nic_max_bytes_per_sec(self) -> float:
        return self.nic_bandwidth_mbps * 1e6 / 8

    @property
    def mem_total_bytes(self) -> float:
        return self.mem_total_gb * 1024 ** 3

    @classmethod
    def from_json(cls, path: str) -> SystemSpec:
        with open(path) as f:
            data = json.load(f)
        valid = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in valid})


# ═══════════════════════════════════════════════════════════════════════
# BaselineProfile — Statistics derived from real Zabbix data
# ═══════════════════════════════════════════════════════════════════════

class BaselineProfile:
    """Per-feature mean, std, and cross-feature correlation matrix.

    Three ways to obtain one:

    1. ``BaselineProfile.from_json(specs_path)`` — load from system_specs.json
    2. ``BaselineProfile.from_csv(csv_path)`` — auto-compute from Zabbix CSV
    3. Direct constructor with dicts + ndarray
    """

    def __init__(
        self,
        means: Dict[str, float],
        stds: Dict[str, float],
        correlation: Optional[np.ndarray] = None,
    ):
        self.means = means
        self.stds = stds
        n = len(FEATURE_COLS)
        self.correlation = (
            np.array(correlation, dtype=np.float64)
            if correlation is not None
            else np.eye(n)
        )

    # ── Factory: from system_specs.json ──────────────────────────────

    @classmethod
    def from_json(cls, path: str) -> BaselineProfile:
        with open(path) as f:
            data = json.load(f)
        bl = data.get('baseline', {})
        means = {k: v['mean'] for k, v in bl.items() if k in _FEAT_IDX}
        stds = {k: v['std'] for k, v in bl.items() if k in _FEAT_IDX}
        # Fill in any missing extended-feature stats from _EXTENDED_BASELINE
        for feat, (m, s) in _EXTENDED_BASELINE.items():
            means.setdefault(feat, m)
            stds.setdefault(feat, s)
        # Only honour the JSON correlation matrix if its dimensions match
        # the current FEATURE_COLS — otherwise fall back to identity (the
        # generator will rebuild a sensible PSD from per-attack overrides).
        corr = data.get('baseline_correlation')
        n = len(FEATURE_COLS)
        corr_arr = np.array(corr) if corr else None
        if corr_arr is not None and corr_arr.shape != (n, n):
            corr_arr = None
        return cls(means, stds, corr_arr)

    # ── Factory: auto-compute from real CSV ──────────────────────────

    @classmethod
    def from_csv(cls, csv_path: str, feature_cols: Optional[List[str]] = None) -> BaselineProfile:
        """Compute baseline by IQR-filtering outliers from a Zabbix CSV.

        Any feature missing from the CSV (e.g. extended HTTP-log features
        on a CSV that hasn't been re-seeded yet) is back-filled from
        ``_EXTENDED_BASELINE`` so the generator can still produce a full
        21-feature dataset.
        """
        from .common_utils import load_zabbix_csv

        if feature_cols is None:
            feature_cols = FEATURE_COLS

        df = load_zabbix_csv(csv_path, show_summary=False)
        present = [c for c in feature_cols if c in df.columns]
        missing = [c for c in feature_cols if c not in df.columns]

        feat = df[present].dropna()

        # IQR outlier filter → keep "normal" regime
        q25 = feat.quantile(0.25)
        q75 = feat.quantile(0.75)
        iqr = q75 - q25
        mask = ~((feat < (q25 - 1.5 * iqr)) | (feat > (q75 + 1.5 * iqr))).any(axis=1)
        clean = feat[mask]

        means = {c: float(clean[c].mean()) for c in present}
        stds = {c: float(clean[c].std()) for c in present}

        # Back-fill anything missing from CSV using extended baseline defaults
        for c in missing:
            if c in _EXTENDED_BASELINE:
                m, s = _EXTENDED_BASELINE[c]
                means[c] = m
                stds[c] = s
            else:
                means[c] = 0.0
                stds[c] = 1.0

        # Correlation matrix only over present features; pad with identity
        if len(present) == len(feature_cols):
            corr = clean.corr().values
        else:
            corr = None  # let the constructor use identity

        return cls(means, stds, corr)

    # ── Helpers ──────────────────────────────────────────────────────

    def cholesky(self) -> np.ndarray:
        """Cholesky factor of the nearest PSD correlation matrix."""
        eigvals, eigvecs = np.linalg.eigh(self.correlation)
        eigvals = np.maximum(eigvals, 1e-8)
        psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(psd))
        psd = psd / np.outer(d, d)
        np.fill_diagonal(psd, 1.0)
        return np.linalg.cholesky(psd)


# ═══════════════════════════════════════════════════════════════════════
# Attack Profiles — Realistic, spec-aware
# ═══════════════════════════════════════════════════════════════════════
#
# Each function returns ``{feature: (mean, std)}`` at *moderate* intensity.
# The generator scales deviation from the normal baseline by the intensity
# multiplier, so profiles should represent the "characteristic" attack
# signature at full strength.
#
# Values are calibrated against the real Ubuntu-quannh baseline:
#   cpu_user ~8 %, net_in ~3.5 KB/s, disk_write ~4 ops/s, etc.

def _normal_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Normal server operation — baseline Zabbix metrics.

    Characteristics:
    - All metrics within 1-2 standard deviations of historical mean
    - CPU mostly idle (80-95 %), sporadic user/system activity from cron, logs
    - Memory steady at baseline, minimal swap usage
    - Disk I/O from filesystem cache, log rotation, periodic writes
    - Network at baseline level (monitoring, DNS, NTP, SSH keepalive)
    - No sustained resource saturation in any dimension
    """
    return {f: (bl.means[f], bl.stds[f]) for f in FEATURE_COLS}


def _cryptominer_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Cryptocurrency miner (XMRig, RandomX, PhoenixMiner, CGMiner).

    Real-world forensic signature:
    - cpu_user: 92-99 % across ALL cores (hash computation is pure userspace)
    - cpu_system: very low 1-3 % (minimal kernel calls during mining)
    - cpu_iowait: near zero (no disk dependency whatsoever)
    - cpu_idle: 0-3 % (cores fully saturated by miner threads)
    - Memory: +5-10 % from miner working set (~200-500 MB for RandomX DAG)
    - Swap: unchanged (miner memory footprint is bounded and stable)
    - Disk: COMPLETELY unchanged (mining is pure CPU compute, no disk I/O)
    - Network: small periodic stratum pool comm every 10-30s (~1.5x baseline)
      (job submissions ~100 bytes, share submissions ~200 bytes)

    KEY DIFFERENTIATOR from fork_bomb:
    - cpu_user >> cpu_system (95% vs 2.5%) — fork_bomb has BOTH at ~48 %
    - Memory NOT saturated (baseline + 8 %) — fork_bomb → 96 %+
    - Extremely STEADY over time (no spikes) — fork_bomb is instant onset
    - Network unchanged — fork_bomb drops to near zero
    - Swap unchanged — fork_bomb maxes out swap

    KEY DIFFERENTIATOR from normal high-CPU workload:
    - cpu_user pegged at 95 %+ for HOURS (abnormally sustained)
    - cpu_system abnormally LOW (normal workloads have higher system %)
    - Disk completely flat (normal workloads do some I/O)
    """
    b = bl.means
    return {
        'cpu_user_pct':    (95.0, 2.0),           # all cores mining, very tight std
        'cpu_system_pct':  (2.5, 0.8),            # minimal kernel activity
        'cpu_iowait_pct':  (0.02, 0.01),          # no disk dependency at all
        'cpu_idle_pct':    (1.5, 1.0),            # fully saturated
        'mem_used_pct':    (b['mem_used_pct'] + 8, 3.0),  # miner working set ~200-500MB
        'swap_used_pct':   (b['swap_used_pct'], max(b['swap_used_pct'] * 0.2, 0.3)),
        'disk_used_pct':   (b['disk_used_pct'], 0.3),     # FLAT — no disk change
        'disk_read_rate':  (b['disk_read_rate'], max(b['disk_read_rate'] * 0.2, 0.3)),
        'disk_write_rate': (b['disk_write_rate'], max(b['disk_write_rate'] * 0.2, 0.3)),
        'net_in_bytes':    (b['net_in_bytes'] * 1.5, b['net_in_bytes'] * 0.4),
        'net_out_bytes':   (b['net_out_bytes'] * 1.3, b['net_out_bytes'] * 0.3),
    }


def _ddos_flood_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """DDoS SYN / UDP / HTTP flood attack.

    Real-world forensic signature:
    - net_in: 50-500x baseline, saturating NIC bandwidth with flood packets
    - cpu_system: 25-45 % from kernel softirq processing (ksoftirqd per-CPU)
    - cpu_user: 15-30 % from userspace connection handling (nginx, iptables)
    - cpu_idle: reduced but NOT zero (packets queued in backlog)
    - Memory: elevated from SYN backlog + nf_conntrack table filling
    - Disk: stays FLAT — flood packets are dropped/rejected, NOT stored
    - iowait: near ZERO — no disk write bottleneck whatsoever
    - disk_write: only slightly elevated from syslog/journal/fail2ban
    - disk_read: at baseline (no data being read from disk)
    - net_out: moderate from RST/ICMP unreachable auto-responses

    KEY DIFFERENTIATOR from heavy_transfer:
    - Disk usage does NOT grow — flood traffic is dropped, not saved to disk
    - iowait stays near zero — no disk write bottleneck
    - disk_read/write remain at baseline — no data being stored
    - net_out moderate (RST responses) — heavy_transfer net_out is tiny ACKs

    KEY DIFFERENTIATOR from brute_force:
    - CONTINUOUS flood (sudden_spike) — brute_force is rhythmic oscillation
    - net_in 10-100x higher — brute_force is ~30 KB/s
    - cpu_system much higher (35 %) — brute_force is ~18 %
    """
    b = bl.means
    nic_cap = spec.nic_max_bytes_per_sec
    return {
        # Lowered means + wider std (Apr 2026) — real small-VM DDoS captures
        # show CPU only 10-15% user / 4-12% system at peak (not the 22/38
        # values from a fully-loaded server). Wider std now spans both
        # mild VM floods AND heavier-load production floods.
        'cpu_user_pct':    (15.0, 12.0),          # 3-30% range covers mild→heavy
        'cpu_system_pct':  (18.0, 14.0),          # 4-40% range
        'cpu_iowait_pct':  (0.2, 0.15),           # near zero — no disk bottleneck
        'cpu_idle_pct':    (60.0, 20.0),          # often still mostly idle on small VM
        'mem_used_pct':    (b['mem_used_pct'] + 10, 8.0),  # conntrack + SYN backlog
        'swap_used_pct':   (b['swap_used_pct'] + 2, 3.0),  # slight swap from mem pressure
        'disk_used_pct':   (b['disk_used_pct'] + 0.2, 0.3), # FLAT — nothing stored
        'disk_read_rate':  (b['disk_read_rate'] * 0.8, 1.5), # low — no disk reads
        'disk_write_rate': (b['disk_write_rate'] * 1.5, 3.0), # journal/syslog only
        # net_in spans 5K-400K — covers brief bursts on small VMs through
        # sustained heavier floods. Real captures peak 130-190 KB/s.
        'net_in_bytes':    (min(120_000.0, nic_cap * 0.3), 110_000.0),
        # net_out spans wide range: small RST/ICMP up to reflected-DDoS
        # amplification (~600 KB/s) when target replies to every flood
        # packet. Wide std covers both regimes.
        'net_out_bytes':   (250_000.0, 220_000.0),
    }


def _data_exfiltration_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Data exfiltration — filesystem scan → compress → encrypt → upload.

    Real-world forensic signature (APT, insider threat, Cobalt Strike beacon):
    - net_out: 20-200x baseline (data leaving host to attacker C2/dropzone)
    - disk_read: elevated (scanning directories, reading sensitive files)
    - cpu_user: moderate 20-30 % (tar/gzip compression + AES/TLS encryption)
    - cpu_system: moderate 10-15 % (network stack handling large uploads)
    - cpu_iowait: moderate 3-5 % from sequential file reads
    - net_in: stays LOW (only C2 commands and TCP ACKs, ~2x baseline)
    - disk_write: low (temporary staging, or piped directly to network)
    - disk_used: unchanged or slightly decreased (no new data written)
    - Memory: elevated from file buffers + compression working set

    KEY DIFFERENTIATOR from heavy_transfer:
    - net_OUT is massive — heavy_transfer has massive net_IN
    - net_IN stays low — heavy_transfer has massive net_IN
    - disk_READ is high — heavy_transfer has high disk_WRITE
    - disk_used does NOT grow — heavy_transfer disk grows rapidly

    KEY DIFFERENTIATOR from ddos_flood:
    - net_OUT is the dominant signal — DDoS has massive net_IN
    - cpu_user is moderate (compression) — DDoS cpu_system dominant
    - disk_read is elevated — DDoS disk is flat
    """
    b = bl.means
    nic_cap = spec.nic_max_bytes_per_sec
    return {
        'cpu_user_pct':    (25.0, 7.0),           # compression + TLS encryption
        'cpu_system_pct':  (14.0, 4.0),           # network stack + sendfile()
        'cpu_iowait_pct':  (4.0, 2.5),            # sequential file reads
        'cpu_idle_pct':    (55.0, 8.0),           # not fully saturated
        'mem_used_pct':    (b['mem_used_pct'] + 12, 5.0),  # file buffers + compression
        'swap_used_pct':   (b['swap_used_pct'] + 2, 1.5),  # slight from buffer pressure
        'disk_used_pct':   (b['disk_used_pct'] - 1, 1.5),  # may decrease as data leaves
        'disk_read_rate':  (65.0, 25.0),           # scanning + reading target files
        'disk_write_rate': (b['disk_write_rate'] * 1.5, 2.5), # minimal staging
        'net_in_bytes':    (b['net_in_bytes'] * 2, 2000.0),   # C2 commands only
        'net_out_bytes':   (min(300_000.0, nic_cap * 0.3), 120_000.0), # massive upload
    }


def _ransomware_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Ransomware file encryption (WannaCry, LockBit, REvil, BlackCat pattern).

    Real-world forensic signature (read → encrypt in memory → write cycle):
    - disk_read + disk_write: both spike HIGH and are nearly SYMMETRIC
      Each file: read original → encrypt in memory → write .encrypted copy
    - cpu_user: 40-55 % from AES-256/RSA/ChaCha20 encryption computation
    - cpu_system: 12-18 % from filesystem calls, buffer management, I/O sched
    - cpu_iowait: 25-35 % (I/O scheduler saturated from constant disk churn)
    - cpu_idle: near zero (CPU busy encrypting AND waiting for I/O)
    - disk_used: climbs 15-25 % (encrypted copies written before originals deleted)
    - Network: MINIMAL — only brief C2 key-exchange at start, then autonomous
    - Memory: elevated from encryption buffers + open file handles
    - Swap: moderate increase from encryption process memory pressure

    KEY DIFFERENTIATOR from heavy_transfer:
    - disk_read ≈ disk_write (symmetric) — heavy_transfer has write >> read
    - net_in/out are MINIMAL — heavy_transfer has massive net_in
    - cpu_user is HIGH (encryption) — heavy_transfer is moderate (I/O-bound)

    KEY DIFFERENTIATOR from disk_failure:
    - Disk I/O is HIGH but CONSISTENT (moderate std) — well-structured reads
    - disk_failure I/O is ERRATIC (std >> mean) — timeouts and retries
    - cpu_user is HIGH (encryption) — disk_failure cpu_user is LOW (apps blocked)

    KEY DIFFERENTIATOR from data_exfiltration:
    - disk_read AND disk_write both high — exfiltration has disk_write LOW
    - Network nearly silent — exfiltration has massive net_out
    """
    b = bl.means
    return {
        'cpu_user_pct':    (48.0, 10.0),          # AES/RSA encryption workload
        'cpu_system_pct':  (16.0, 4.0),           # filesystem calls, buffer mgmt
        'cpu_iowait_pct':  (28.0, 8.0),           # constant disk churn saturates I/O
        'cpu_idle_pct':    (5.0, 3.0),            # near saturation
        'mem_used_pct':    (b['mem_used_pct'] + 18, 6.0),  # encryption buffers + handles
        'swap_used_pct':   (b['swap_used_pct'] + 8, 4.0),  # encryption memory pressure
        'disk_used_pct':   (b['disk_used_pct'] + 22, 8.0),  # encrypted copies accumulate
        'disk_read_rate':  (85.0, 30.0),           # reading originals to encrypt
        'disk_write_rate': (95.0, 35.0),           # writing encrypted copies
        'net_in_bytes':    (b['net_in_bytes'] * 1.3, 1000.0), # C2 key exchange only
        'net_out_bytes':   (b['net_out_bytes'] * 1.1, 800.0), # ransom beacon only
    }


def _memory_leak_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Application memory leak — unbounded allocation / missing free().

    Real-world forensic signature (Java heap leak, C malloc without free):
    - mem_used: ramps toward 92-98 % over hours/days (slow accumulation)
    - swap_used: kicks in heavily (35-65 %) once physical RAM fills
    - cpu_user: moderately elevated from GC pressure, OOM scoring, malloc overhead
    - cpu_system: elevated from kswapd/kcompactd page-fault handling
    - cpu_iowait: increases as swap I/O becomes frequent (4-8 %)
    - disk_write: elevated from swap-out activity (pages written to swap)
    - disk_read: elevated from swap-in on page faults
    - Network: unchanged (memory leak is internal to application)
    - disk_used: unchanged (leak is in RAM/swap, not filesystem)
    - cpu_idle: still has idle time (not CPU-bound, it's memory-bound)

    KEY DIFFERENTIATOR from fork_bomb:
    - SLOW progression (ramp over hours/days) — fork_bomb is instant (seconds)
    - cpu_user is MODERATE (20 %) — fork_bomb maxes both cpu to ~48 %
    - cpu_system is LOW (10 %) — fork_bomb has cpu_system at ~48 %
    - Network unchanged — fork_bomb drops network to near zero
    - Still has cpu_idle (64 %) — fork_bomb has ~0 % idle

    KEY DIFFERENTIATOR from ransomware:
    - No disk I/O pattern — ransomware has symmetric high read+write
    - mem_used is the DOMINANT signal — ransomware disk_used is dominant
    - Network completely normal — ransomware has minimal C2
    """
    b = bl.means
    return {
        'cpu_user_pct':    (20.0, 7.0),           # GC pressure, malloc overhead
        'cpu_system_pct':  (10.0, 4.0),           # kswapd, page-fault handling
        'cpu_iowait_pct':  (5.0, 3.0),            # swap I/O as RAM fills
        'cpu_idle_pct':    (63.0, 8.0),           # not CPU-bound (memory-bound)
        'mem_used_pct':    (92.0, 3.5),           # approaching exhaustion
        'swap_used_pct':   (48.0, 14.0),          # heavy swap once RAM fills
        'disk_used_pct':   (b['disk_used_pct'] + 1, 1.0),  # unchanged (leak is in RAM)
        'disk_read_rate':  (10.0, 6.0),            # swap-in on page faults
        'disk_write_rate': (15.0, 8.0),            # swap-out activity
        'net_in_bytes':    (b['net_in_bytes'], max(b['net_in_bytes'] * 0.3, 400)),
        'net_out_bytes':   (b['net_out_bytes'], max(b['net_out_bytes'] * 0.3, 400)),
    }


def _fork_bomb_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Fork bomb — exponential process replication (:(){ :|:& };:).

    Real-world forensic signature on a {spec.cpu_cores}-core system:
    - cpu_user ~48 %: child processes spinning (execve, process init code)
    - cpu_system ~48 %: kernel fork()/clone()/schedule() overhead dominates
    - cpu_idle: 0-1 % (complete CPU saturation within seconds of trigger)
    - cpu_iowait: low 2-3 % (minimal disk — mostly swap thrashing)
    - Memory: instantly saturated to 96 %+ (each process adds task_struct + stack)
    - Swap: maxes out 70-85 % (OOM-killer struggles to keep up)
    - Network: drops to near ZERO (TCP/IP stack can't schedule packet processing)
    - Disk write: elevated from swap-out + core dumps
    - Disk read: some swap-in attempts
    - disk_used: slight increase from /proc entries + core dumps

    KEY DIFFERENTIATOR from cryptominer:
    - cpu_user ≈ cpu_system (BOTH ~48 %) — cryptominer has user=95%, system=2%
    - Memory SATURATED (96 %+) — cryptominer only baseline + 8 %
    - INSTANT onset (seconds) — cryptominer is sustained/steady from start
    - Network DROPS to zero — cryptominer network is unchanged
    - Swap MAXED — cryptominer swap unchanged

    KEY DIFFERENTIATOR from memory_leak:
    - INSTANT saturation (sudden_spike) — memory_leak is slow ramp over hours
    - BOTH CPU types maxed — memory_leak has moderate CPU
    - Network DROPS — memory_leak network unchanged
    """
    b = bl.means
    return {
        'cpu_user_pct':    (48.0, 3.5),           # child process execution (tight range)
        'cpu_system_pct':  (48.0, 3.5),           # fork()/clone() kernel overhead
        'cpu_iowait_pct':  (2.5, 1.5),            # swap thrashing
        'cpu_idle_pct':    (0.5, 0.4),            # total saturation
        'mem_used_pct':    (97.0, 1.5),           # task_struct flood fills RAM
        'swap_used_pct':   (80.0, 10.0),          # desperate swapout
        'disk_used_pct':   (b['disk_used_pct'] + 3, 1.5),  # /proc + core dumps
        'disk_read_rate':  (10.0, 7.0),            # swap-in attempts
        'disk_write_rate': (28.0, 12.0),           # swap-out + core dumps
        'net_in_bytes':    (b['net_in_bytes'] * 0.1, 200.0),  # TCP stack overwhelmed
        'net_out_bytes':   (b['net_out_bytes'] * 0.08, 150.0), # can't send anything
    }


def _brute_force_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """SSH / authentication brute force (Hydra, Medusa, Crowbar, Ncrack).

    Real-world forensic signature (rhythmic login attempts ~10-100/sec):
    - net_in: rhythmic bursts of SSH handshake packets (~35 KB/s, oscillating)
    - net_out: moderate responses (SSH banner + "Permission denied" packets)
    - cpu_system: moderate oscillating (PAM + bcrypt/SHA-512 per login attempt)
    - cpu_user: LOW (brute force is mostly kernel-side auth processing)
    - disk_write: oscillating in SYNC with net_in (auth.log + journal + fail2ban)
    - disk_read: slight elevation (reading /etc/shadow, /etc/pam.d per attempt)
    - Memory: barely changed (SSH sessions are lightweight ~1-5 MB each)
    - Swap: unchanged (memory not under pressure)
    - disk_used: minimal increase (auth.log growth, ~100 bytes per attempt)
    - cpu_iowait: slight from log writing

    KEY DIFFERENTIATOR from ddos_flood:
    - OSCILLATING pattern (attempt → wait → retry) — DDoS is continuous flood
    - net_in is moderate ~35 KB — DDoS net_in is 500 KB+
    - cpu_user is LOW — DDoS cpu_system is dominant at 38 %
    - disk_write OSCILLATES in sync with net_in — DDoS disk stays flat

    KEY DIFFERENTIATOR from normal:
    - net_in ~10x normal baseline with RHYTHMIC oscillation
    - disk_write ~6x normal and synchronized with network bursts
    - cpu_system elevated vs normal but not extreme
    """
    b = bl.means
    return {
        'cpu_user_pct':    (8.0, 4.0),            # mostly kernel-side auth
        'cpu_system_pct':  (18.0, 6.0),           # PAM + bcrypt per attempt
        'cpu_iowait_pct':  (0.8, 0.5),            # slight from log I/O
        'cpu_idle_pct':    (70.0, 8.0),           # not saturated
        'mem_used_pct':    (b['mem_used_pct'] + 3, 2.5),  # SSH sessions ~1-5 MB
        'swap_used_pct':   (b['swap_used_pct'] + 0.5, 0.8), # unchanged
        'disk_used_pct':   (b['disk_used_pct'] + 0.3, 0.4),  # auth.log growth
        'disk_read_rate':  (6.0, 3.5),             # /etc/shadow, PAM configs
        'disk_write_rate': (22.0, 12.0),           # auth.log + journal + fail2ban
        'net_in_bytes':    (35_000.0, 15_000.0),   # SSH handshake bursts
        'net_out_bytes':   (15_000.0, 8_000.0),    # "Permission denied" responses
    }


def _disk_failure_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Hardware disk failure — bad sectors, I/O errors, controller timeouts.

    Real-world forensic signature (SMART warnings, sector remapping, head crash):
    - cpu_iowait: EXTREME 45-70 % (kernel blocked waiting for failed disk ops)
    - disk_read/write: ERRATIC — the diagnostic key is std >> mean
      (0 ops/s during timeouts, then burst retries — very inconsistent)
    - disk_read and disk_write are UNCORRELATED (each fails independently)
    - cpu_system: elevated 10-15 % from kernel I/O retry logic, error handling
    - cpu_user: LOW 4-8 % (applications blocked on I/O, can't make progress)
    - cpu_idle: reduced but variable (depends on timeout/retry cycles)
    - disk_used: often near full (failures common on aging, near-full disks)
    - Memory: largely unaffected (disk failure is hardware, not memory)
    - Network: unchanged (failure is local to disk subsystem)
    - Swap: may increase slightly if swap partition is on the failing disk

    KEY DIFFERENTIATOR from ransomware:
    - Disk I/O is ERRATIC (std >> mean) — ransomware I/O is consistently high
    - disk_read and disk_write UNCORRELATED — ransomware has R≈W (symmetric)
    - cpu_user is LOW (apps blocked) — ransomware cpu_user is HIGH (encryption)
    - Network is NORMAL — ransomware has minimal but present C2 traffic

    KEY DIFFERENTIATOR from heavy_transfer:
    - Disk I/O is ERRATIC — heavy_transfer has sustained high write
    - iowait EXTREME (58 %) — heavy_transfer moderate (12 %)
    - Network is NORMAL — heavy_transfer has massive net_in
    - cpu_user LOW — heavy_transfer has moderate cpu
    """
    b = bl.means
    return {
        'cpu_user_pct':    (6.0, 3.5),            # apps blocked on I/O
        'cpu_system_pct':  (12.0, 4.0),           # kernel retry logic, error handling
        'cpu_iowait_pct':  (58.0, 14.0),          # EXTREME — waiting for broken disk
        'cpu_idle_pct':    (22.0, 10.0),          # variable between timeouts
        'mem_used_pct':    (b['mem_used_pct'] + 2, 3.5),  # largely unaffected
        'swap_used_pct':   (b['swap_used_pct'] + 3, 3.0),  # slight if swap on bad disk
        'disk_used_pct':   (92.0, 4.0),           # aging full disks fail more
        'disk_read_rate':  (18.0, 55.0),           # ERRATIC: std >> mean (key signal)
        'disk_write_rate': (12.0, 45.0),           # ERRATIC: std >> mean (key signal)
        'net_in_bytes':    (b['net_in_bytes'], max(b['net_in_bytes'] * 0.3, 400)),
        'net_out_bytes':   (b['net_out_bytes'], max(b['net_out_bytes'] * 0.3, 400)),
    }


def _heavy_transfer_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Heavy data transfer — apt upgrade, git clone, dataset download, rsync, scp.

    Real-world forensic signature (legitimate large data operation):
    - net_in: very high (large download, 50-500x baseline)
    - disk_used: GROWS rapidly as downloaded data is stored to filesystem
    - disk_write: high (writing downloaded data to disk)
    - disk_read: elevated (extraction, decompression, package processing)
    - cpu_iowait: elevated 10-20 % (disk write pressure from bulk data)
    - cpu_system: elevated 25-40 % (kernel I/O handling, decompression, sendfile)
    - cpu_user: moderate 15-25 % (dpkg, tar, gunzip, apt post-install scripts)
    - net_out: stays LOW (only TCP ACKs, ~2x baseline)
    - Memory: elevated from download buffers + decompression working sets
    - Swap: may increase from buffer cache pressure

    KEY DIFFERENTIATOR from ddos_flood:
    - Disk usage GROWS 10-20 % (net_in → disk) — DDoS disk stays FLAT
    - iowait elevated 12 % (disk bottleneck) — DDoS iowait near zero
    - disk_write HIGH (storing data) — DDoS disk_write at baseline
    - net_out LOW (just ACKs) — DDoS net_out moderate (RST responses)

    KEY DIFFERENTIATOR from data_exfiltration:
    - net_IN is massive — exfiltration has massive net_OUT
    - disk_WRITE is high — exfiltration has high disk_READ
    - disk_used GROWS — exfiltration disk may shrink

    KEY DIFFERENTIATOR from ransomware:
    - disk_write >> disk_read (asymmetric) — ransomware R ≈ W (symmetric)
    - net_in is MASSIVE — ransomware net is minimal
    - cpu_user MODERATE — ransomware cpu_user HIGH (encryption)
    """
    b = bl.means
    nic_cap = spec.nic_max_bytes_per_sec
    return {
        'cpu_user_pct':    (20.0, 8.0),           # dpkg, tar, post-install scripts
        'cpu_system_pct':  (32.0, 10.0),          # kernel I/O, decompression
        'cpu_iowait_pct':  (14.0, 5.0),           # disk write pressure from bulk data
        'cpu_idle_pct':    (28.0, 12.0),          # not fully saturated
        'mem_used_pct':    (b['mem_used_pct'] + 12, 7.0),  # download + decompression buffers
        'swap_used_pct':   (b['swap_used_pct'] + 8, 5.0),  # buffer cache pressure
        'disk_used_pct':   (b['disk_used_pct'] + 18, 7.0),  # GROWS as data saved
        'disk_read_rate':  (45.0, 22.0),           # extraction / package processing
        'disk_write_rate': (65.0, 28.0),           # writing downloaded data (> read)
        'net_in_bytes':    (min(400_000.0, nic_cap * 0.5), 180_000.0),  # large download
        'net_out_bytes':   (b['net_out_bytes'] * 2, 4000.0),  # minimal TCP ACKs only
    }


def _sql_injection_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """SQL Injection — sustained payload spam against a vulnerable endpoint.

    Real-world forensic signature (sqlmap, custom curl loop, automated scanner):
    - Apache access log fills with requests carrying SQL tokens in the
      query string: ``index.php?id=' OR 1=1 --``,
      ``id=1 UNION SELECT user,pass FROM users``, ``id=1; DROP TABLE``, etc.
    - http_sqli_pattern_count: spikes from ~0 to 200-2000/min (THE key signal)
    - http_5xx_count: spikes — malformed SQL crashes the app or DB driver
    - http_4xx_count: elevated — many payloads hit 400/404 (validation, missing params)
    - http_req_rate: sustained high (300-3000 req/min for active scan)
    - cpu_user: moderate (Apache/PHP/MySQL handling payloads)
    - cpu_system: moderate (network stack + frequent forks if mod_php)
    - net_in: moderate (each request carries 200-2000 byte payload)
    - net_out: moderate (error pages or DB dumps in responses)
    - tcp_established: elevated (Apache worker connections held open briefly)
    - tcp_time_wait: HIGH — short-lived HTTP keep-alive=off connections
    - Disk: largely unchanged (logs grow but disk_used is %, slow growth)

    KEY DIFFERENTIATOR from ddos_flood:
    - http_sqli_pattern_count is huge — DDoS doesn't carry SQL tokens
    - net_in is MODERATE (~50 KB/s) — DDoS net_in is 500 KB+/s saturating NIC
    - tcp_syn_recv stays normal — DDoS sees massive SYN flood
    - http_5xx is APPLICATION errors — DDoS 5xx is server overload

    KEY DIFFERENTIATOR from brute_force:
    - http_* features are the dominant signal — brute_force has auth_fail_count
    - Targets HTTP layer not SSH — auth_fail_count near baseline
    - cpu_system is lower (~12%) — brute_force PAM/bcrypt is more CPU-heavy

    KEY DIFFERENTIATOR from normal high-traffic browsing:
    - http_sqli_pattern_count >> 0 (normal users don't send SQL tokens)
    - http_5xx_count elevated (normal users don't trigger app errors at scale)
    """
    b = bl.means
    return {
        'cpu_user_pct':    (18.0, 6.0),           # Apache + PHP handling payloads
        'cpu_system_pct':  (12.0, 4.0),           # network stack + log writes
        'cpu_iowait_pct':  (1.5, 1.0),            # log/db writes
        'cpu_idle_pct':    (68.0, 8.0),           # not saturated
        'mem_used_pct':    (b['mem_used_pct'] + 5, 3.0),  # apache workers + db conns
        'swap_used_pct':   (b['swap_used_pct'] + 1, 1.0),
        'disk_used_pct':   (b['disk_used_pct'] + 0.4, 0.4),  # log growth
        'disk_read_rate':  (8.0, 4.0),             # db queries on disk
        'disk_write_rate': (18.0, 8.0),            # access.log + db writes
        'net_in_bytes':    (50_000.0, 20_000.0),   # ~5 req/s × 1KB payload
        'net_out_bytes':   (35_000.0, 18_000.0),   # error/data responses
    }


def _slow_http_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Slow HTTP attack — slowloris / slowhttptest -c 3000 -H -i 10 -r 200.

    Real-world forensic signature (low-and-slow connection exhaustion):
    - The attacker opens THOUSANDS of HTTP connections and sends headers
      one byte at a time, never finishing the request. Apache's
      MaxClients fills up and legitimate clients are denied service.
    - tcp_established: EXTREMELY HIGH (~3000 vs ~75 baseline) — the
      defining signature. Connections sit half-open for minutes.
    - tcp_syn_recv: NORMAL — handshakes complete cleanly, this is NOT
      a SYN flood. (key differentiator from ddos_flood)
    - tcp_time_wait: LOW — connections are HELD, not closed.
    - net_in_bytes: VERY LOW (~2-5 KB/s) — only a trickle of partial
      headers. (key differentiator from ddos_flood / heavy_transfer)
    - net_out_bytes: VERY LOW — server is waiting for request body.
    - cpu_user: LOW (~3-6 %) — attack uses almost no compute.
    - cpu_system: SLIGHTLY ELEVATED (~5-10 %) — kernel managing many sockets.
    - cpu_idle: HIGH (~80 %+) — server sits idle while waiting.
    - http_req_rate: LOW — connections never complete a request, so
      almost nothing is logged. (key differentiator from sql_injection)
    - http_sqli_pattern_count: ~0 — no payloads.
    - http_5xx_count: MODERATE — once MaxClients is hit, Apache
      returns 503/500 to new connections.
    - http_4xx_count: LOW — no malformed app params.
    - mem_used_pct: SLIGHTLY ELEVATED — apache workers holding state.
    - proc_num: SLIGHT INCREASE — apache spawns up to MaxClients workers.
    - ctx_switches: ELEVATED — kernel polling many idle sockets.
    - Disk: unchanged.

    KEY DIFFERENTIATOR from ddos_flood:
    - tcp_syn_recv is NORMAL (~110) vs ddos's 490+
    - net_in is LOW (~5 KB/s) vs ddos's 500+ KB/s
    - cpu_system is LOW vs ddos's 35 %
    - http_req_rate is LOW vs ddos's 800+/min

    KEY DIFFERENTIATOR from sql_injection:
    - tcp_established is FAR higher (~3000 vs ~100) — slow_http is the
      ONLY attack that holds 1000+ concurrent connections.
    - http_sqli_pattern_count = 0 vs sqli's 220+/min
    - http_req_rate is LOW vs sqli's 280+/min

    KEY DIFFERENTIATOR from heavy_transfer:
    - net_in/net_out both VERY LOW vs heavy_transfer's high net_in
    - tcp_established 30x higher than heavy_transfer
    """
    b = bl.means
    return {
        'cpu_user_pct':    (4.5, 2.5),             # almost no compute
        'cpu_system_pct':  (8.0, 3.0),             # kernel socket management
        'cpu_iowait_pct':  (0.4, 0.3),             # negligible I/O
        'cpu_idle_pct':    (82.0, 6.0),            # server is bored
        'mem_used_pct':    (b['mem_used_pct'] + 4, 2.5),  # apache workers
        'swap_used_pct':   (b['swap_used_pct'] + 0.3, 0.5),
        'disk_used_pct':   (b['disk_used_pct'] + 0.1, 0.2),
        'disk_read_rate':  (1.5, 1.0),
        'disk_write_rate': (4.0, 2.5),             # error_log entries
        'net_in_bytes':    (3_500.0, 1_500.0),     # ~3 KB/s trickle of partial headers
        'net_out_bytes':   (2_500.0, 1_200.0),     # server waiting silently
    }


ATTACK_PROFILES = {
    'normal':             _normal_profile,
    'cryptominer':        _cryptominer_profile,
    'ddos_flood':         _ddos_flood_profile,
    'data_exfiltration':  _data_exfiltration_profile,
    'ransomware':         _ransomware_profile,
    'memory_leak':        _memory_leak_profile,
    'fork_bomb':          _fork_bomb_profile,
    'brute_force':        _brute_force_profile,
    'disk_failure':       _disk_failure_profile,
    'heavy_transfer':     _heavy_transfer_profile,
    'sql_injection':      _sql_injection_profile,
    'slow_http':          _slow_http_profile,
}


# ═══════════════════════════════════════════════════════════════════════
# Extended-feature deltas
# ═══════════════════════════════════════════════════════════════════════
# Each base profile (above) defines the 11 system-metric (mean, std) pairs.
# The 10 extended features (TCP/process/auth/HTTP) are produced by:
#
#   value = baseline_mean[feature] + delta_mean   (with delta_std for variance)
#
# The deltas below capture the characteristic *deviation from baseline* for
# each attack — DDoS spikes tcp_syn_recv, brute_force spikes auth_fail_count,
# sql_injection spikes http_* features, etc.  Attacks not listed default to
# (0, baseline_std) — i.e. the new features stay at their normal baseline.
#
# Baseline values for the extended features come from real Zabbix data
# (see seed_new_features.py docstring) — the means/stds are stored in
# _EXTENDED_BASELINE below and used when system_specs.json doesn't include them.

_EXTENDED_BASELINE: Dict[str, Tuple[float, float]] = {
    # (mean, std) — derived from real Ubuntu-quannh data and synthetic seeding
    'tcp_established':         ( 75.0,  45.0),
    'tcp_syn_recv':            (110.0, 200.0),   # bursty (77% zeros, occasional 400+)
    'tcp_time_wait':           (190.0, 175.0),
    'proc_num':                (470.0,  80.0),
    'ctx_switches':           (2950.0, 2250.0),
    'auth_fail_count':         (  1.5,   4.5),   # background scanner noise
    'http_sqli_pattern_count': (  0.3,   0.8),   # essentially zero in normal browsing
    'http_5xx_count':          (  0.5,   1.5),   # occasional app errors
    'http_4xx_count':          (  2.0,   4.0),   # 404s from missing assets
    'http_req_rate':           ( 12.0,  15.0),   # ~12 req/min normal browsing
}

# Per-attack DELTA from extended baseline, expressed as (delta_mean, std_mult).
# delta_mean is ADDED to _EXTENDED_BASELINE mean; std is multiplied.
_EXTENDED_DELTAS: Dict[str, Dict[str, Tuple[float, float]]] = {
    'normal': {},

    'cryptominer': {
        # Mining is steady CPU — barely touches network, no auth/web activity
        'tcp_established':  (   5.0,  0.6),     # slightly elevated from pool comm
        'ctx_switches':     ( 800.0,  0.7),     # crypto threads scheduled
        'proc_num':         (  10.0,  0.5),     # miner process(es)
    },

    'ddos_flood': {
        # SYN flood is THE signature: tcp_syn_recv explodes, established climbs.
        # Variance widened (Apr 2026) — real captures from low-traffic VMs
        # show bursty, lower-magnitude floods (peaks 190-510 syn_recv) than
        # the original sustained 380-mean profile. We now span 30-700.
        'tcp_syn_recv':     ( 250.0,  3.0),     # bursty spikes — wide range
        'tcp_established':  ( 180.0,  3.0),     # variable connection counts
        'tcp_time_wait':    ( 600.0,  2.5),     # connection churn aftermath
        'ctx_switches':     (5000.0,  2.0),     # softirq packet processing
        'proc_num':         (  18.0,  1.5),
        # Floods often hit web tier too — moderate http signal as side-effect
        'http_req_rate':    ( 500.0,  2.5),
        'http_5xx_count':   (  40.0,  2.0),
    },

    'data_exfiltration': {
        # SIGNATURE: massive net_OUT via single established TLS tunnel.
        # Sharpened (Apr 2026) — explicitly SUPPRESS tcp_syn_recv (real exfil
        # uses one persistent C2 conn, not many half-open SYNs) and HTTP
        # features (no public endpoint hits). This prevents the classifier
        # from claiming exfiltration on reflected-DDoS captures whose
        # net_out happens to be high but tcp_syn_recv > 100.
        'tcp_syn_recv':     (-100.0,  0.3),     # near-zero, very tight (5-15)
        'tcp_established':  (  20.0,  0.6),     # one outbound C2 tunnel
        'tcp_time_wait':    (-150.0,  0.3),     # connections HELD open
        'ctx_switches':     ( 600.0,  0.7),
        'http_sqli_pattern_count': (0.0, 0.3),  # no SQL payloads
        'http_5xx_count':   (  0.0,  0.3),      # no public errors
        'http_4xx_count':   (  0.0,  0.3),
        'http_req_rate':    ( -8.0,  0.3),      # no HTTP traffic at all
        'auth_fail_count':  (  0.0,  0.2),      # not auth-related
    },

    'ransomware': {
        'proc_num':         (  60.0,  0.8),     # encryption workers
        'ctx_switches':     (3000.0,  1.2),
    },

    'memory_leak': {
        'proc_num':         ( -20.0,  0.5),     # process barely changes count
        'ctx_switches':     ( 400.0,  0.6),
    },

    'fork_bomb': {
        # FORK BOMB SIGNATURE: process count explodes, ctx_switches goes wild
        'proc_num':         ( 350.0,  1.5),     # child process explosion
        'ctx_switches':     (15000.0, 1.8),     # constant scheduling
        'tcp_established':  ( -50.0,  0.5),     # network dies as system overwhelmed
    },

    'brute_force': {
        # AUTH BRUTE FORCE SIGNATURE: auth_fail_count is the killer feature.
        # Variance widened (Apr 2026) — real Hydra captures show bursty
        # auth.log writes (113 → 0 → 23 → 18 → 0 across consecutive minutes),
        # so we let auth_fail_count span 5-130 and tcp_syn_recv 10-200.
        'auth_fail_count':  (  45.0,  3.0),     # bursty 5-130 fails/min
        'tcp_syn_recv':     (  80.0,  2.5),     # ssh handshake bursts (10-200)
        'tcp_established':  (  40.0,  2.0),     # variable established conns
        'ctx_switches':     (1500.0,  1.5),     # PAM auth per attempt
    },

    'disk_failure': {
        'ctx_switches':     ( 500.0,  0.6),
    },

    'heavy_transfer': {
        'tcp_established':  (  40.0,  0.6),     # download connections
        'ctx_switches':     (1500.0,  0.9),
    },

    'sql_injection': {
        # SQL INJECTION SIGNATURE: HTTP-log features dominate.
        # Strengthened (Apr 2026) for the curl-loop demo: ~5 req/s
        # carrying SQL tokens against a vulnerable index.php?id=...
        # endpoint. Pushed http_sqli_pattern_count higher and tightened
        # variance so XGBoost has a sharper margin vs ddos_flood.
        'http_sqli_pattern_count': ( 320.0, 1.1),  # huge: payload tokens in nearly every req
        'http_5xx_count':          ( 140.0, 1.2),  # malformed SQL → app 500s
        'http_4xx_count':          ( 110.0, 1.1),  # 400/404 from invalid params
        'http_req_rate':           ( 320.0, 1.1),  # sustained ~5 req/s = 300/min
        # Side-effects on system metrics
        'tcp_established':         (  25.0, 0.7),  # apache worker connections
        'tcp_time_wait':           ( 250.0, 1.0),  # short-lived HTTP conns churn
        'ctx_switches':            (1800.0, 1.0),  # apache worker scheduling
        'proc_num':                (  15.0, 0.5),
    },

    'slow_http': {
        # SLOW HTTP SIGNATURE: connection-exhaustion attack.
        # Defining feature: tcp_established is enormous because slowloris
        # holds thousands of half-open HTTP connections. Critically,
        # tcp_syn_recv stays NORMAL (handshakes complete cleanly) and
        # net_in stays LOW (only trickle of partial headers).
        'tcp_established':         (2900.0, 0.4),  # ~3000 held connections, low variance
        'tcp_syn_recv':            ( -50.0, 0.4),  # NORMAL — not a SYN flood
        'tcp_time_wait':           (-150.0, 0.5),  # connections HELD, not closed
        'proc_num':                ( 120.0, 0.5),  # apache spawns up to MaxClients workers
        'ctx_switches':            (4500.0, 0.8),  # kernel polls many idle sockets
        # HTTP-log features stay LOW (key differentiator from sql_injection):
        'http_sqli_pattern_count': (   0.0, 1.0),  # no payloads at all
        'http_req_rate':           ( -10.0, 0.4),  # almost nothing logged (requests never finish)
        'http_5xx_count':          (  35.0, 1.0),  # 503 once MaxClients exhausted
        'http_4xx_count':          (   2.0, 0.6),  # negligible
        'auth_fail_count':         (   0.0, 0.3),  # not auth-related
    },
}


def _apply_extended_features(
    profile: Dict[str, Tuple[float, float]],
    attack_type: str,
) -> Dict[str, Tuple[float, float]]:
    """Augment a base 11-feature profile with the 10 extended features.

    Uses ``_EXTENDED_BASELINE`` + ``_EXTENDED_DELTAS[attack_type]`` so that
    each attack profile only needs to define its 11 base values; the rest
    fall in automatically with attack-appropriate deltas.
    """
    deltas = _EXTENDED_DELTAS.get(attack_type, {})
    for feat, (base_mean, base_std) in _EXTENDED_BASELINE.items():
        if feat in profile:
            continue  # explicit override already provided
        d_mean, std_mult = deltas.get(feat, (0.0, 1.0))
        profile[feat] = (max(0.0, base_mean + d_mean), base_std * std_mult)
    return profile


# ═══════════════════════════════════════════════════════════════════════
# Attack-specific correlation overrides
# ═══════════════════════════════════════════════════════════════════════
# Pairs of features whose correlation should DIFFER from the normal
# baseline during a specific attack.  The generator modifies the
# baseline correlation matrix with these overrides and projects back
# to the nearest positive-semidefinite matrix.

CORRELATION_OVERRIDES: Dict[str, Dict[Tuple[str, str], float]] = {
    'normal': {},

    'cryptominer': {
        ('cpu_user_pct', 'cpu_idle_pct'):     -0.99,   # deterministic inverse: idle = 100 - user
        ('cpu_user_pct', 'cpu_system_pct'):   -0.40,   # user eats system's share
        ('cpu_user_pct', 'cpu_iowait_pct'):   -0.30,   # no I/O during mining
        ('cpu_user_pct', 'disk_read_rate'):   -0.10,   # mining doesn't touch disk
        ('cpu_user_pct', 'disk_write_rate'):  -0.10,   # mining doesn't touch disk
        ('cpu_user_pct', 'net_in_bytes'):      0.20,   # slight: pool comm during mining
        ('disk_used_pct', 'disk_write_rate'): -0.05,   # disk completely static
    },

    'ddos_flood': {
        ('net_in_bytes',  'cpu_system_pct'):   0.85,   # softirq from flood packets
        ('net_in_bytes',  'net_out_bytes'):    0.70,   # RST/ICMP auto-responses
        ('net_in_bytes',  'mem_used_pct'):     0.60,   # conntrack table fills with net_in
        ('net_in_bytes',  'disk_used_pct'):   -0.10,   # KEY: disk does NOT grow from flood
        ('net_in_bytes',  'disk_write_rate'):  0.10,   # only journal/syslog entries
        ('net_in_bytes',  'cpu_iowait_pct'):  -0.20,   # KEY: no disk I/O bottleneck
        ('net_in_bytes',  'disk_read_rate'):  -0.10,   # no disk reads from flood
        ('cpu_system_pct','cpu_user_pct'):     0.30,   # both elevated during flood
        ('cpu_system_pct','mem_used_pct'):     0.50,   # kernel mem for packet processing
    },

    'data_exfiltration': {
        ('disk_read_rate', 'net_out_bytes'):   0.85,   # read files → upload (primary signal)
        ('cpu_user_pct',   'disk_read_rate'):  0.55,   # compress while reading
        ('cpu_user_pct',   'net_out_bytes'):   0.65,   # TLS encryption during upload
        ('net_out_bytes',  'cpu_system_pct'):  0.50,   # network stack handles upload
        ('net_in_bytes',   'net_out_bytes'):  -0.30,   # KEY: in stays LOW while out spikes
        ('disk_read_rate', 'disk_write_rate'): 0.10,   # reading not writing
        ('disk_used_pct',  'disk_read_rate'): -0.20,   # disk may shrink as data read
        ('cpu_iowait_pct', 'disk_read_rate'):  0.50,   # sequential file reads
    },

    'ransomware': {
        ('disk_read_rate',  'disk_write_rate'): 0.92,  # KEY: symmetric read → encrypt → write
        ('cpu_iowait_pct',  'disk_read_rate'):  0.85,  # I/O wait from disk churn
        ('cpu_iowait_pct',  'disk_write_rate'): 0.85,  # I/O wait from disk churn
        ('cpu_user_pct',    'disk_read_rate'):  0.75,   # AES encryption while reading
        ('cpu_user_pct',    'disk_write_rate'): 0.70,   # encryption → immediate write
        ('disk_used_pct',   'disk_write_rate'): 0.60,   # disk fills with encrypted copies
        ('net_in_bytes',    'disk_read_rate'): -0.20,   # network minimal during encryption
        ('net_out_bytes',   'disk_write_rate'):-0.15,   # network minimal during encryption
    },

    'memory_leak': {
        ('mem_used_pct',  'swap_used_pct'):    0.88,   # swap kicks in as RAM fills
        ('swap_used_pct', 'cpu_iowait_pct'):   0.65,   # swap I/O causes iowait
        ('swap_used_pct', 'disk_write_rate'):  0.55,   # swap-out writes to disk
        ('swap_used_pct', 'disk_read_rate'):   0.45,   # swap-in reads from disk
        ('mem_used_pct',  'cpu_system_pct'):   0.50,   # kswapd + page-fault handling
        ('mem_used_pct',  'cpu_user_pct'):     0.40,   # GC pressure from low memory
        ('net_in_bytes',  'mem_used_pct'):    -0.05,   # network completely unrelated
        ('disk_used_pct', 'mem_used_pct'):    -0.05,   # disk unrelated to memory leak
    },

    'fork_bomb': {
        ('cpu_user_pct',  'cpu_system_pct'):   0.55,   # KEY: BOTH spike together (~48% each)
        ('mem_used_pct',  'swap_used_pct'):    0.92,   # instant memory exhaustion
        ('cpu_user_pct',  'mem_used_pct'):     0.75,   # processes consume CPU + memory
        ('cpu_system_pct','mem_used_pct'):     0.70,   # fork() overhead + memory fill
        ('swap_used_pct', 'disk_write_rate'):  0.60,   # desperate swap-out
        ('net_in_bytes',  'cpu_user_pct'):    -0.60,   # KEY: network DROPS as CPU maxes
        ('net_out_bytes', 'cpu_system_pct'):  -0.55,   # TCP stack can't process
        ('cpu_idle_pct',  'cpu_user_pct'):    -0.95,   # zero idle during bomb
    },

    'brute_force': {
        ('net_in_bytes',   'cpu_system_pct'):   0.75,  # auth processing per attempt
        ('net_in_bytes',   'disk_write_rate'):  0.70,  # logging each attempt to auth.log
        ('cpu_system_pct', 'disk_write_rate'):  0.55,  # PAM + journal write
        ('net_in_bytes',   'net_out_bytes'):    0.65,  # request → response pattern
        ('net_in_bytes',   'disk_read_rate'):   0.40,  # reading /etc/shadow per attempt
        ('cpu_user_pct',   'cpu_system_pct'):  -0.20,  # KEY: user stays LOW, system spikes
        ('mem_used_pct',   'net_in_bytes'):     0.10,  # memory barely changes
        ('disk_used_pct',  'disk_write_rate'):  0.30,  # slow log growth
    },

    'disk_failure': {
        ('cpu_iowait_pct',  'disk_read_rate'):  0.45,  # weakened: erratic disk
        ('cpu_iowait_pct',  'disk_write_rate'): 0.45,  # weakened: erratic disk
        ('disk_read_rate',  'disk_write_rate'): 0.20,  # KEY: UNCORRELATED (each fails randomly)
        ('cpu_iowait_pct',  'cpu_idle_pct'):   -0.80,  # iowait eats idle
        ('cpu_user_pct',    'cpu_iowait_pct'): -0.50,  # apps blocked, can't use CPU
        ('cpu_system_pct',  'cpu_iowait_pct'):  0.40,  # kernel retry during waits
        ('net_in_bytes',    'disk_read_rate'): -0.05,  # network completely unrelated
        ('mem_used_pct',    'cpu_iowait_pct'): -0.05,  # memory unrelated to disk
    },

    'heavy_transfer': {
        ('net_in_bytes',   'disk_write_rate'):  0.88,  # KEY: download → write to disk
        ('net_in_bytes',   'disk_used_pct'):    0.82,  # KEY: disk GROWS as data arrives
        ('net_in_bytes',   'cpu_iowait_pct'):   0.72,  # write pressure → iowait
        ('disk_write_rate','cpu_iowait_pct'):   0.78,  # write operations cause iowait
        ('disk_write_rate','disk_used_pct'):    0.75,  # writes fill disk
        ('cpu_system_pct', 'net_in_bytes'):     0.62,  # kernel I/O handling
        ('disk_read_rate', 'disk_write_rate'):  0.55,  # extraction after download
        ('net_in_bytes',   'net_out_bytes'):   -0.10,  # KEY: out stays LOW (just ACKs)
        ('cpu_user_pct',   'disk_read_rate'):   0.40,  # dpkg/tar processing
    },

    'sql_injection': {
        # KEY: HTTP-log features move together as the scan ramps
        ('http_sqli_pattern_count', 'http_req_rate'):    0.92,
        ('http_sqli_pattern_count', 'http_5xx_count'):   0.78,  # bad SQL → 500
        ('http_sqli_pattern_count', 'http_4xx_count'):   0.62,  # bad SQL → 400/404
        ('http_req_rate',           'http_5xx_count'):   0.70,
        ('http_req_rate',           'http_4xx_count'):   0.55,
        ('http_5xx_count',          'http_4xx_count'):   0.40,
        # System-level side effects
        ('http_req_rate',           'net_in_bytes'):     0.65,  # payloads add up
        ('http_req_rate',           'cpu_user_pct'):     0.55,  # apache/php load
        ('http_req_rate',           'cpu_system_pct'):   0.45,  # net stack load
        ('http_req_rate',           'tcp_established'):  0.55,  # apache workers
        ('http_req_rate',           'tcp_time_wait'):    0.70,  # short-lived HTTP conns
        # KEY differentiators (negative correlations)
        ('http_sqli_pattern_count', 'tcp_syn_recv'):    -0.10,  # NOT a SYN flood
        ('http_sqli_pattern_count', 'auth_fail_count'): -0.05,  # NOT brute-force
    },

    'slow_http': {
        # KEY: tcp_established is the dominant feature, completely
        # decoupled from network throughput (the whole point of the attack)
        ('tcp_established', 'proc_num'):         0.75,   # apache spawns workers per conn
        ('tcp_established', 'mem_used_pct'):     0.55,   # workers consume RAM
        ('tcp_established', 'ctx_switches'):     0.60,   # kernel polls many sockets
        ('tcp_established', 'http_5xx_count'):   0.45,   # MaxClients → 503s
        # KEY differentiators — the unique slow_http fingerprint:
        ('tcp_established', 'net_in_bytes'):    -0.30,   # high conns, ZERO traffic
        ('tcp_established', 'net_out_bytes'):   -0.30,   # server silent
        ('tcp_established', 'tcp_syn_recv'):    -0.05,   # NOT a SYN flood
        ('tcp_established', 'cpu_user_pct'):    -0.20,   # NOT compute-heavy
        ('tcp_established', 'cpu_idle_pct'):     0.40,   # server idle while choked
        ('tcp_established', 'http_req_rate'):   -0.40,   # conns never complete a request
        ('tcp_established', 'tcp_time_wait'):   -0.25,   # conns HELD not closed
        # http_* features stay near zero — break their normal correlations
        ('http_sqli_pattern_count', 'http_req_rate'):   0.05,
    },
}


# ═══════════════════════════════════════════════════════════════════════
# Temporal Patterns
# ═══════════════════════════════════════════════════════════════════════

TEMPORAL_PATTERNS: Dict[str, Dict[str, str]] = {
    'normal':            {},
    'cryptominer':       {
        'cpu_user_pct': 'steady', 'cpu_idle_pct': 'steady',
        'cpu_system_pct': 'steady',                    # all CPU metrics extremely stable
        'net_in_bytes': 'oscillating',                 # periodic stratum pool comm
        'net_out_bytes': 'oscillating',                # periodic share submissions
    },
    'ddos_flood':        {
        # Real low-traffic captures show bursty floods (1-3 spike minutes
        # within a 10-minute window), not sustained saturation. Use
        # bursty_spike for the network-side signals.
        'net_in_bytes': 'bursty_spike',                # bursty flood spikes
        'net_out_bytes': 'bursty_spike',               # RST responses follow
        'cpu_system_pct': 'bursty_spike',              # kernel softirq spikes with packets
        'tcp_syn_recv': 'bursty_spike',                # SYN flood is sparse spikes
        'tcp_established': 'bursty_spike',
        'mem_used_pct': 'ramp_up',                     # conntrack table fills gradually
    },
    'data_exfiltration': {
        'net_out_bytes': 'ramp_up',                    # upload accelerates as scan finds files
        'disk_read_rate': 'ramp_up',                   # scanning deeper into filesystem
        'cpu_user_pct': 'ramp_up',                     # more compression/encryption work
        'cpu_iowait_pct': 'ramp_up',                   # more sequential reads
        'cpu_system_pct': 'ramp_up',                   # network stack load increases
    },
    'ransomware':        {
        'disk_read_rate': 'ramp_up',                   # encryption accelerates through files
        'disk_write_rate': 'ramp_up',                  # writing encrypted copies
        'disk_used_pct': 'ramp_up',                    # encrypted copies accumulate
        'cpu_iowait_pct': 'ramp_up',                   # I/O pressure builds
        'cpu_user_pct': 'ramp_up',                     # encryption load increases
        'swap_used_pct': 'ramp_up',                    # memory pressure builds
    },
    'memory_leak':       {
        'mem_used_pct': 'ramp_up',                     # memory slowly fills (key signal)
        'swap_used_pct': 'ramp_up',                    # swap kicks in after RAM fills
        'cpu_iowait_pct': 'ramp_up',                   # swap I/O increases over time
        'disk_write_rate': 'ramp_up',                  # swapout activity increases
        'disk_read_rate': 'ramp_up',                   # swapin from page faults
    },
    'fork_bomb':         {
        'cpu_user_pct': 'sudden_spike',                # instant CPU saturation
        'cpu_system_pct': 'sudden_spike',              # kernel fork() overhead instant
        'mem_used_pct': 'sudden_spike',                # memory fills within seconds
        'swap_used_pct': 'sudden_spike',               # swap immediately after RAM
        'cpu_idle_pct': 'ramp_down',                   # idle drops to zero
        'net_in_bytes': 'ramp_down',                   # network dies as system overwhelmed
        'net_out_bytes': 'ramp_down',                  # TCP stack can't send
    },
    'brute_force':       {
        # Real Hydra/Medusa captures show 113 fails one minute, 0 the next.
        # bursty_spike on auth_fail and tcp matches that better than smooth
        # oscillation; keep oscillating for disk/cpu since logging is steadier.
        'auth_fail_count': 'bursty_spike',             # sparse high-fail minutes
        'tcp_syn_recv':    'bursty_spike',             # bursty handshake spikes
        'tcp_established': 'bursty_spike',
        'net_in_bytes': 'bursty_spike',                # rhythmic login bursts
        'net_out_bytes': 'bursty_spike',
        'disk_write_rate': 'oscillating',              # logging synced with attempts
        'cpu_system_pct': 'oscillating',               # PAM auth per attempt
        'disk_read_rate': 'oscillating',
    },
    'disk_failure':      {
        'cpu_iowait_pct': 'ramp_up',                  # worsens as disk degrades
        'disk_read_rate': 'oscillating',               # erratic: timeout → burst retry
        'disk_write_rate': 'oscillating',              # erratic: timeout → burst retry
        'cpu_system_pct': 'ramp_up',                   # more kernel retries over time
        'cpu_idle_pct': 'ramp_down',                   # less idle as iowait grows
    },
    'heavy_transfer':    {
        'net_in_bytes': 'ramp_up',                     # download accelerates
        'disk_write_rate': 'ramp_up',                  # writes follow downloads
        'disk_used_pct': 'ramp_up',                    # disk fills gradually
        'cpu_iowait_pct': 'ramp_up',                   # write pressure builds
        'disk_read_rate': 'ramp_up',                   # extraction increases
        'cpu_system_pct': 'ramp_up',                   # I/O handling load grows
        'swap_used_pct': 'ramp_up',                    # buffer cache pressure
    },
    'sql_injection':     {
        # Sustained scan with rising rate as the attacker iterates payloads
        'http_sqli_pattern_count': 'sudden_spike',     # scan starts abruptly
        'http_req_rate':           'sudden_spike',     # rate jumps when loop begins
        'http_5xx_count':          'ramp_up',          # errors accumulate as payloads diversify
        'http_4xx_count':          'ramp_up',
        'tcp_time_wait':           'ramp_up',          # connection churn builds
        'net_in_bytes':            'sudden_spike',     # payloads start flowing
    },
    'slow_http':         {
        # Connections accumulate gradually as slowloris opens new ones
        # while keeping old ones alive (via -i 10s drip-feed).
        'tcp_established': 'ramp_up',                  # builds over minutes
        'proc_num':        'ramp_up',                  # apache workers spawn
        'mem_used_pct':    'ramp_up',                  # workers consume RAM
        'ctx_switches':    'ramp_up',                  # kernel pressure builds
        'http_5xx_count':  'ramp_up',                  # 503s once MaxClients hits
        'cpu_idle_pct':    'steady',                   # server stays idle throughout
    },
}

# Diurnal multipliers (24 entries, index 0 = midnight).
# Represents typical server load variation over a day.
_DIURNAL: Dict[str, List[float]] = {
    'cpu_user_pct': [
        0.6, 0.5, 0.4, 0.4, 0.4, 0.5, 0.7, 0.8,
        1.0, 1.2, 1.3, 1.3, 1.2, 1.3, 1.3, 1.2,
        1.1, 1.0, 0.9, 0.8, 0.8, 0.7, 0.7, 0.6,
    ],
    'net_in_bytes': [
        0.5, 0.4, 0.3, 0.3, 0.3, 0.4, 0.6, 0.8,
        1.0, 1.3, 1.4, 1.4, 1.3, 1.4, 1.4, 1.3,
        1.2, 1.0, 0.8, 0.7, 0.6, 0.5, 0.5, 0.5,
    ],
    'net_out_bytes': [
        0.5, 0.4, 0.3, 0.3, 0.3, 0.4, 0.6, 0.8,
        1.0, 1.3, 1.4, 1.4, 1.3, 1.4, 1.4, 1.3,
        1.2, 1.0, 0.8, 0.7, 0.6, 0.5, 0.5, 0.5,
    ],
    'mem_used_pct': [
        0.90, 0.85, 0.85, 0.85, 0.85, 0.90, 0.95, 1.00,
        1.05, 1.10, 1.10, 1.10, 1.10, 1.10, 1.10, 1.05,
        1.00, 1.00, 0.95, 0.95, 0.90, 0.90, 0.90, 0.90,
    ],
}

# Burst noise config: probability per timestep, magnitude range (× std)
_BURST_CFG: Dict[str, Dict] = {
    'disk_read_rate':  {'prob': 0.08, 'mag': (3.0, 8.0)},
    'disk_write_rate': {'prob': 0.06, 'mag': (2.0, 6.0)},
    'net_in_bytes':    {'prob': 0.05, 'mag': (2.0, 5.0)},
    'net_out_bytes':   {'prob': 0.04, 'mag': (2.0, 4.0)},
    'cpu_user_pct':    {'prob': 0.03, 'mag': (1.5, 3.0)},
    'cpu_system_pct':  {'prob': 0.02, 'mag': (1.5, 2.5)},
}


# ═══════════════════════════════════════════════════════════════════════
# Noise & Pattern Generators
# ═══════════════════════════════════════════════════════════════════════

def _build_attack_correlation(
    baseline: BaselineProfile,
    attack_type: str,
) -> np.ndarray:
    """Build per-attack correlation matrix: baseline + overrides → nearest PSD."""
    corr = baseline.correlation.copy()
    for (fi, fj), target in CORRELATION_OVERRIDES.get(attack_type, {}).items():
        i, j = _FEAT_IDX[fi], _FEAT_IDX[fj]
        corr[i, j] = target
        corr[j, i] = target

    # Project to nearest positive-semidefinite correlation matrix
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-8)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    psd = psd / np.outer(d, d)
    np.fill_diagonal(psd, 1.0)
    return psd


def _correlated_ar1_noise(
    n_timesteps: int,
    corr_matrix: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate noise that is AR(1)-temporally correlated AND cross-feature
    correlated via Cholesky decomposition.

    Returns shape ``(n_timesteps, n_features)`` of standard-normal-scale noise.
    """
    n_feat = corr_matrix.shape[0]
    L = np.linalg.cholesky(corr_matrix)

    ar = rng.uniform(0.3, 0.7, n_feat)
    raw = np.zeros((n_timesteps, n_feat))
    innov = rng.standard_normal((n_timesteps, n_feat))
    raw[0] = innov[0]
    for t in range(1, n_timesteps):
        raw[t] = ar * raw[t - 1] + np.sqrt(1 - ar ** 2) * innov[t]

    return raw @ L.T


def _apply_temporal(
    values: np.ndarray,
    pattern: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a temporal evolution pattern to a feature time series."""
    n = len(values)
    if pattern == 'steady':
        return values
    if pattern == 'ramp_up':
        return values * np.linspace(0.3, 1.0, n)
    if pattern == 'ramp_down':
        return values * np.linspace(1.0, 0.3, n)
    if pattern == 'sudden_spike':
        onset = max(1, n // 3)
        scale = np.ones(n)
        scale[:onset] = rng.uniform(0.10, 0.30)
        return values * scale
    if pattern == 'oscillating':
        phase = rng.uniform(0, 2 * np.pi)
        freq = rng.uniform(3.0, 6.0)
        osc = 0.5 + 0.5 * np.sin(np.linspace(phase, phase + freq * np.pi, n))
        return values * osc
    if pattern == 'bursty_spike':
        # Real attacks captured at 60s intervals are mostly-baseline with
        # 1-3 sharp spike timesteps (e.g. SSH brute_force auth.log shows
        # 113 fails one minute, 0 the next, 23 a minute later). Models the
        # "sparse high-intensity moments inside an otherwise quiet window".
        scale = np.full(n, rng.uniform(0.02, 0.15))   # quiet baseline level
        n_spikes = int(rng.integers(1, max(2, n // 3) + 1))
        spike_idx = rng.choice(n, size=min(n_spikes, n), replace=False)
        for i in spike_idx:
            scale[i] = rng.uniform(0.7, 1.3)          # sharp spike
        return values * scale
    return values


def _diurnal_shift(means: Dict[str, float], hour: float) -> Dict[str, float]:
    """Shift baseline means by time-of-day factor (linear interpolation)."""
    shifted = means.copy()
    h = int(hour) % 24
    frac = hour - int(hour)
    for feat, factors in _DIURNAL.items():
        if feat in shifted:
            f = factors[h] + frac * (factors[(h + 1) % 24] - factors[h])
            shifted[feat] *= f
    return shifted


def _inject_bursts(
    window: np.ndarray,
    stds_vec: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject occasional burst noise spikes (additive, proportional to std)."""
    n_t = window.shape[0]
    for feat, cfg in _BURST_CFG.items():
        j = _FEAT_IDX.get(feat)
        if j is None:
            continue
        for t in range(n_t):
            if rng.random() < cfg['prob']:
                mag = rng.uniform(*cfg['mag'])
                dur = min(int(rng.integers(1, 4)), n_t - t)
                for dt in range(dur):
                    window[t + dt, j] += mag / (1 + dt) * stds_vec[j]
    return window


# ═══════════════════════════════════════════════════════════════════════
# Physical Constraint Enforcement
# ═══════════════════════════════════════════════════════════════════════

def _enforce_constraints(window: np.ndarray, spec: SystemSpec) -> np.ndarray:
    """Post-processing: enforce physical laws on generated data.

    1. CPU active + idle = 100 %  (idle = remainder)
    2. All percentages in [0, 100]
    3. All rates >= 0
    4. Network <= NIC bandwidth
    5. Disk IOPS <= disk_max_iops
    """
    idx_u = _FEAT_IDX['cpu_user_pct']
    idx_s = _FEAT_IDX['cpu_system_pct']
    idx_w = _FEAT_IDX['cpu_iowait_pct']
    idx_i = _FEAT_IDX['cpu_idle_pct']

    nic_cap = spec.nic_max_bytes_per_sec
    iops_cap = float(spec.disk_max_iops)

    for t in range(window.shape[0]):
        # Clip percentages
        for feat in _PCT_FEATURES:
            j = _FEAT_IDX[feat]
            window[t, j] = np.clip(window[t, j], 0.0, 100.0)

        # CPU sum constraint: idle = 100 - active
        active = window[t, idx_u] + window[t, idx_s] + window[t, idx_w]
        if active > 100.0:
            scale = 99.5 / active
            window[t, idx_u] *= scale
            window[t, idx_s] *= scale
            window[t, idx_w] *= scale
            active = 99.5
        window[t, idx_i] = max(0.0, 100.0 - active)

        # Clip rates to [0, physical max]
        for feat in FEATURE_COLS:
            if feat not in _PCT_FEATURES:
                j = _FEAT_IDX[feat]
                window[t, j] = max(0.0, window[t, j])

        window[t, _FEAT_IDX['net_in_bytes']]  = min(window[t, _FEAT_IDX['net_in_bytes']], nic_cap)
        window[t, _FEAT_IDX['net_out_bytes']] = min(window[t, _FEAT_IDX['net_out_bytes']], nic_cap)
        window[t, _FEAT_IDX['disk_read_rate']]  = min(window[t, _FEAT_IDX['disk_read_rate']], iops_cap)
        window[t, _FEAT_IDX['disk_write_rate']] = min(window[t, _FEAT_IDX['disk_write_rate']], iops_cap)

        # Clip extended count features (TCP / proc / auth / HTTP-log)
        for feat, cap in _COUNT_CAPS.items():
            j = _FEAT_IDX.get(feat)
            if j is not None:
                window[t, j] = min(max(0.0, window[t, j]), cap)

    return window


# ═══════════════════════════════════════════════════════════════════════
# Default config loader
# ═══════════════════════════════════════════════════════════════════════

def _load_defaults() -> Tuple[SystemSpec, BaselineProfile]:
    """Load SystemSpec + BaselineProfile from the default JSON, or use
    hardcoded fallbacks derived from real Ubuntu-quannh data."""
    if _DEFAULT_SPECS_PATH.exists():
        return (
            SystemSpec.from_json(str(_DEFAULT_SPECS_PATH)),
            BaselineProfile.from_json(str(_DEFAULT_SPECS_PATH)),
        )

    # Fallback: real values from Ubuntu-quannh (zabbix_10k.csv) +
    # extended-feature baselines from real seeded data.
    fallback_means = {
        'cpu_user_pct': 8.0, 'cpu_system_pct': 3.0,
        'cpu_iowait_pct': 0.05, 'cpu_idle_pct': 89.0,
        'mem_used_pct': 52.0, 'swap_used_pct': 3.0,
        'disk_used_pct': 33.0, 'disk_read_rate': 0.5,
        'disk_write_rate': 4.0, 'net_in_bytes': 3500.0,
        'net_out_bytes': 3500.0,
    }
    fallback_stds = {
        'cpu_user_pct': 6.0, 'cpu_system_pct': 2.5,
        'cpu_iowait_pct': 0.08, 'cpu_idle_pct': 6.0,
        'mem_used_pct': 10.0, 'swap_used_pct': 4.0,
        'disk_used_pct': 2.0, 'disk_read_rate': 2.0,
        'disk_write_rate': 3.0, 'net_in_bytes': 3000.0,
        'net_out_bytes': 2000.0,
    }
    for feat, (m, s) in _EXTENDED_BASELINE.items():
        fallback_means.setdefault(feat, m)
        fallback_stds.setdefault(feat, s)
    return SystemSpec(), BaselineProfile(means=fallback_means, stds=fallback_stds)


# ═══════════════════════════════════════════════════════════════════════
# Core Generation Functions
# ═══════════════════════════════════════════════════════════════════════

def generate_attack_windows(
    attack_type: str,
    n_windows: int,
    window_size: int = 10,
    intensity: str = 'moderate',
    rng: Optional[np.random.Generator] = None,
    spec: Optional[SystemSpec] = None,
    baseline: Optional[BaselineProfile] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate sliding-window data for a single attack type.

    Parameters
    ----------
    attack_type : str
        One of ``ATTACK_TYPES``.
    n_windows : int
        Number of ``(window_size, n_features)`` windows to generate.
    window_size : int
        Timesteps per window (default 10).
    intensity : str
        ``'mild'``, ``'moderate'``, or ``'severe'``.
    rng : numpy Generator, optional
    spec : SystemSpec, optional
        Hardware spec.  Loaded from ``system_specs.json`` if omitted.
    baseline : BaselineProfile, optional
        Normal baseline.  Loaded from ``system_specs.json`` if omitted.

    Returns
    -------
    X : ndarray, shape ``(n_windows, window_size, n_features)``
    labels : ndarray, shape ``(n_windows,)``
    """
    if rng is None:
        rng = np.random.default_rng()
    if spec is None or baseline is None:
        _s, _b = _load_defaults()
        spec = spec or _s
        baseline = baseline or _b
    if attack_type not in ATTACK_PROFILES:
        raise ValueError(
            f"Unknown attack: {attack_type}. "
            f"Available: {list(ATTACK_PROFILES.keys())}"
        )

    profile = ATTACK_PROFILES[attack_type](spec, baseline)
    profile = _apply_extended_features(profile, attack_type)
    scale = INTENSITY_SCALES.get(intensity, 1.0)
    patterns = TEMPORAL_PATTERNS.get(attack_type, {})
    label_idx = ATTACK_TYPES.index(attack_type)
    n_feat = len(FEATURE_COLS)

    corr = _build_attack_correlation(baseline, attack_type)
    X = np.zeros((n_windows, window_size, n_feat))

    for w in range(n_windows):
        # ── Per-window randomization ─────────────────────────────────
        hour = rng.uniform(0, 24)

        # Means & stds (intensity-scaled)
        means: Dict[str, float] = {}
        stds_dict: Dict[str, float] = {}
        for feat in FEATURE_COLS:
            base_mean, base_std = profile[feat]
            if attack_type != 'normal':
                nm = baseline.means[feat]
                means[feat] = nm + (base_mean - nm) * scale
            else:
                means[feat] = base_mean
            stds_dict[feat] = base_std * (0.8 + 0.4 * scale)

        # ── DDoS sub-flavor (Apr 2026) ───────────────────────────────
        # Real-world DDoS comes in three main shapes:
        #   (a) ingress flood     — net_in spikes, net_out is just ACKs (33%)
        #   (b) reflected/RST     — net_out spikes, net_in moderate    (33%)
        #   (c) HTTP / L7 flood   — tcp_established + http_req_rate spike
        #                            but net_in/out stay near baseline. This is
        #                            what `ab`/`wrk`/`siege` traffic looks like
        #                            on Zabbix metrics — observed in real
        #                            captures Apr 25 2026.                (34%)
        # We pick one per window so the model learns ALL three patterns and
        # all are protected by the hard-override rule at predict time.
        if attack_type == 'ddos_flood':
            r = rng.random()
            if r < 0.34:
                # (a) ingress-heavy: damp net_out, keep net_in strong
                means['net_out_bytes'] = baseline.means['net_out_bytes'] * 1.5
                stds_dict['net_out_bytes'] *= 0.4
            elif r < 0.67:
                # (b) reflected-heavy: damp net_in, push net_out
                means['net_in_bytes'] = baseline.means['net_in_bytes'] * 1.8
                stds_dict['net_in_bytes'] *= 0.4
                means['net_out_bytes'] = max(means['net_out_bytes'],
                                              350_000.0)
            else:
                # (c) HTTP / L7 flood — calibrated against captured
                # Ubuntu-quannh4 ddos run (20260425_132215):
                #   tcp_established: 55 → ~353 (max ~470)
                #   http_req_rate:   8 → ~2154 (max ~9594)
                #   tcp_time_wait:   253 → ~1034
                #   net.if.in/out:   stay near baseline (~3-6 KB)
                #   cpu_idle drops via cpu_system bump
                means['net_in_bytes'] = baseline.means['net_in_bytes'] * 1.4
                means['net_out_bytes'] = baseline.means['net_out_bytes'] * 1.3
                stds_dict['net_in_bytes'] *= 0.4
                stds_dict['net_out_bytes'] *= 0.4
                # damp tcp_syn_recv — L7 floods complete handshake
                means['tcp_syn_recv'] = max(
                    baseline.means.get('tcp_syn_recv', 110.0) * 0.5, 10.0)
                stds_dict['tcp_syn_recv'] *= 0.3
                # boost established + time_wait + req_rate
                means['tcp_established'] = 350.0
                stds_dict['tcp_established'] *= 0.6
                means['tcp_time_wait'] = 1000.0
                stds_dict['tcp_time_wait'] *= 0.6
                means['http_req_rate'] = 2000.0
                stds_dict['http_req_rate'] *= 1.5
                means['http_5xx_count'] = 60.0
                # cpu_idle drops to ~30% via cpu_system rising
                means['cpu_system_pct'] = 35.0
                stds_dict['cpu_system_pct'] *= 0.6
                means['cpu_idle_pct'] = 32.0
                stds_dict['cpu_idle_pct'] *= 0.6

        # Diurnal shift
        means = _diurnal_shift(means, hour)

        # Stds as array for burst injection
        stds_arr = np.array([stds_dict[f] for f in FEATURE_COLS])

        # ── Generate correlated noise ────────────────────────────────
        noise = _correlated_ar1_noise(window_size, corr, rng)

        win = np.zeros((window_size, n_feat))
        for j, feat in enumerate(FEATURE_COLS):
            win[:, j] = means[feat] + stds_arr[j] * noise[:, j]

        # ── Temporal patterns ────────────────────────────────────────
        for feat, pat in patterns.items():
            j = _FEAT_IDX[feat]
            win[:, j] = _apply_temporal(win[:, j], pat, rng)

        # ── Burst noise ──────────────────────────────────────────────
        win = _inject_bursts(win, stds_arr, rng)

        # ── Physical constraints ─────────────────────────────────────
        win = _enforce_constraints(win, spec)

        X[w] = win

    return X, np.full(n_windows, label_idx, dtype=np.int64)


def generate_attack_dataset(
    samples_per_class: int = 800,
    intensities: Optional[List[str]] = None,
    window_size: int = 10,
    seed: int = 42,
    attack_types: Optional[List[str]] = None,
    spec_path: Optional[str] = None,
    csv_path: Optional[str] = None,
) -> Dict:
    """Generate the full labelled dataset for XGBoost training.

    Backward-compatible with v1.  New optional parameters:

    * **spec_path** — path to ``system_specs.json`` for hardware config
    * **csv_path** — path to a real Zabbix CSV to auto-derive baseline

    Returns
    -------
    dict with keys ``X``, ``labels``, ``label_names``, ``intensities``,
    ``attack_types``, ``feature_cols``.
    """
    if intensities is None:
        intensities = ['mild', 'moderate', 'severe']
    if attack_types is None:
        attack_types = ATTACK_TYPES

    # ── Load config ──────────────────────────────────────────────────
    if spec_path and Path(spec_path).exists():
        spec = SystemSpec.from_json(spec_path)
        baseline = BaselineProfile.from_json(spec_path)
    else:
        spec, baseline = _load_defaults()

    if csv_path and Path(csv_path).exists():
        baseline = BaselineProfile.from_csv(csv_path)

    rng = np.random.default_rng(seed)
    per_int = samples_per_class // len(intensities)
    remainder = samples_per_class - per_int * len(intensities)

    all_X: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_names: List[str] = []
    all_int: List[str] = []

    for attack in attack_types:
        for i, intens in enumerate(intensities):
            n = per_int + (remainder if i == 0 else 0)
            X, labels = generate_attack_windows(
                attack_type=attack,
                n_windows=n,
                window_size=window_size,
                intensity=intens if attack != 'normal' else 'moderate',
                rng=rng,
                spec=spec,
                baseline=baseline,
            )
            all_X.append(X)
            all_labels.append(labels)
            all_names.extend([attack] * n)
            all_int.extend([intens] * n)

    X_all = np.concatenate(all_X)
    labels_all = np.concatenate(all_labels)

    idx = rng.permutation(len(X_all))
    return {
        'X': X_all[idx],
        'labels': labels_all[idx],
        'label_names': np.array(all_names)[idx],
        'intensities': np.array(all_int)[idx],
        'attack_types': attack_types,
        'feature_cols': FEATURE_COLS,
    }


# ═══════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════

def get_attack_summary(
    spec: Optional[SystemSpec] = None,
    baseline: Optional[BaselineProfile] = None,
) -> pd.DataFrame:
    """Pretty summary of each attack's mean metric signature."""
    if spec is None or baseline is None:
        _s, _b = _load_defaults()
        spec = spec or _s
        baseline = baseline or _b

    rows = []
    for attack in ATTACK_TYPES:
        prof = ATTACK_PROFILES[attack](spec, baseline)
        row = {'attack_type': attack}
        for feat in FEATURE_COLS:
            m, s = prof[feat]
            row[f'{feat}_mean'] = round(m, 2)
            row[f'{feat}_std'] = round(s, 2)
        rows.append(row)
    return pd.DataFrame(rows).set_index('attack_type')


def calibrate_baseline(
    csv_path: str,
    output_path: Optional[str] = None,
) -> BaselineProfile:
    """Compute baseline from a real Zabbix CSV and optionally persist to JSON.

    Usage::

        bl = calibrate_baseline('data/zabbix_10k.csv', 'utils/system_specs.json')
    """
    bl = BaselineProfile.from_csv(csv_path)
    if output_path:
        p = Path(output_path)
        data = json.loads(p.read_text()) if p.exists() else {}
        data['baseline'] = {
            f: {'mean': round(bl.means[f], 4), 'std': round(bl.stds[f], 4)}
            for f in FEATURE_COLS
        }
        data['baseline_correlation'] = [
            [round(x, 6) for x in row] for row in bl.correlation.tolist()
        ]
        p.write_text(json.dumps(data, indent=2))
    return bl
