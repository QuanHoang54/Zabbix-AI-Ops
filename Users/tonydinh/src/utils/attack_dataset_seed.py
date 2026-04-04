"""
Attack Dataset Seeder v2 — Realistic, spec-aware attack pattern generation.

Produces supervised training data with 9 classes (normal + 8 attack types).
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
]

FEATURE_COLS: List[str] = [
    'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
    'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
    'disk_read_rate', 'disk_write_rate', 'net_in_bytes', 'net_out_bytes',
]

_FEAT_IDX: Dict[str, int] = {f: i for i, f in enumerate(FEATURE_COLS)}

# Percentage features clipped to [0, 100]
_PCT_FEATURES = {
    'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
    'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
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
        corr = data.get('baseline_correlation')
        return cls(means, stds, np.array(corr) if corr else None)

    # ── Factory: auto-compute from real CSV ──────────────────────────

    @classmethod
    def from_csv(cls, csv_path: str, feature_cols: Optional[List[str]] = None) -> BaselineProfile:
        """Compute baseline by IQR-filtering outliers from a Zabbix CSV."""
        from .common_utils import load_zabbix_csv

        if feature_cols is None:
            feature_cols = FEATURE_COLS

        df = load_zabbix_csv(csv_path, show_summary=False)
        feat = df[feature_cols].dropna()

        # IQR outlier filter → keep "normal" regime
        q25 = feat.quantile(0.25)
        q75 = feat.quantile(0.75)
        iqr = q75 - q25
        mask = ~((feat < (q25 - 1.5 * iqr)) | (feat > (q75 + 1.5 * iqr))).any(axis=1)
        clean = feat[mask]

        means = {c: float(clean[c].mean()) for c in feature_cols}
        stds = {c: float(clean[c].std()) for c in feature_cols}
        corr = clean.corr().values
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
    """Normal operation — matches real Zabbix baseline."""
    return {f: (bl.means[f], bl.stds[f]) for f in FEATURE_COLS}


def _cryptominer_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Sustained CPU saturation from mining process.

    Signature on a {spec.cpu_cores}-core system:
    - cpu_user pegs 92-99 % (all cores mining SHA-256 / RandomX)
    - cpu_idle drops to 0-3 %
    - Memory +5-10 % (mining process working set ~200-500 MB)
    - Network: periodic pool comm ~1.5x normal (stratum protocol)
    - Disk: unchanged (mining is pure compute)
    """
    b = bl.means
    return {
        'cpu_user_pct':    (95.0, 2.5),
        'cpu_system_pct':  (2.5, 1.0),
        'cpu_iowait_pct':  (0.03, 0.02),
        'cpu_idle_pct':    (2.0, 1.5),
        'mem_used_pct':    (b['mem_used_pct'] + 8, 4.0),
        'swap_used_pct':   (b['swap_used_pct'], max(b['swap_used_pct'] * 0.5, 0.5)),
        'disk_used_pct':   (b['disk_used_pct'], 1.5),
        'disk_read_rate':  (b['disk_read_rate'], max(b['disk_read_rate'] * 0.3, 0.5)),
        'disk_write_rate': (b['disk_write_rate'], max(b['disk_write_rate'] * 0.3, 0.5)),
        'net_in_bytes':    (b['net_in_bytes'] * 1.5, b['net_in_bytes'] * 0.5),
        'net_out_bytes':   (b['net_out_bytes'] * 1.3, b['net_out_bytes'] * 0.4),
    }


def _ddos_flood_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """DDoS SYN / UDP flood.

    Signature:
    - net_in 50-500x baseline (bounded by NIC)
    - cpu_system spikes (kernel softirq packet processing)
    - Memory elevated (SYN backlog + conntrack table)
    - disk_write elevated (syslog / journal, fail2ban)
    """
    b = bl.means
    nic_cap = spec.nic_max_bytes_per_sec
    return {
        'cpu_user_pct':    (25.0, 12.0),
        'cpu_system_pct':  (35.0, 10.0),
        'cpu_iowait_pct':  (0.5, 0.3),
        'cpu_idle_pct':    (35.0, 15.0),
        'mem_used_pct':    (b['mem_used_pct'] + 15, 8.0),
        'swap_used_pct':   (b['swap_used_pct'] + 5, 4.0),
        'disk_used_pct':   (b['disk_used_pct'] + 1, 1.5),
        'disk_read_rate':  (b['disk_read_rate'] * 1.2, 3.0),
        'disk_write_rate': (b['disk_write_rate'] * 3, 10.0),
        'net_in_bytes':    (min(500_000.0, nic_cap * 0.7), 200_000.0),
        'net_out_bytes':   (80_000.0, 40_000.0),
    }


def _data_exfiltration_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Data exfiltration — filesystem scan, compress, upload.

    Signature:
    - net_out 20-200x baseline (data leaving the host)
    - disk_read elevated (scanning files)
    - cpu_user moderate (compression / encryption before upload)
    - net_in stays low (C2 commands only)
    """
    b = bl.means
    nic_cap = spec.nic_max_bytes_per_sec
    return {
        'cpu_user_pct':    (22.0, 8.0),
        'cpu_system_pct':  (12.0, 5.0),
        'cpu_iowait_pct':  (3.0, 2.0),
        'cpu_idle_pct':    (60.0, 10.0),
        'mem_used_pct':    (b['mem_used_pct'] + 10, 6.0),
        'swap_used_pct':   (b['swap_used_pct'] + 2, 2.0),
        'disk_used_pct':   (b['disk_used_pct'], 2.0),
        'disk_read_rate':  (60.0, 30.0),
        'disk_write_rate': (b['disk_write_rate'] * 1.5, 3.0),
        'net_in_bytes':    (b['net_in_bytes'] * 2, 3000.0),
        'net_out_bytes':   (min(300_000.0, nic_cap * 0.3), 150_000.0),
    }


def _ransomware_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Ransomware — read, encrypt, rewrite file cycle.

    Signature:
    - disk_read + disk_write both spike (symmetric heavy I/O)
    - cpu_user elevated (AES / RSA encryption)
    - cpu_iowait spikes (constant disk churn)
    - disk_used climbs (encrypted copies before deleting originals)
    - Network minimal (only C2 key-exchange)
    """
    b = bl.means
    return {
        'cpu_user_pct':    (50.0, 12.0),
        'cpu_system_pct':  (15.0, 5.0),
        'cpu_iowait_pct':  (25.0, 10.0),
        'cpu_idle_pct':    (8.0, 5.0),
        'mem_used_pct':    (b['mem_used_pct'] + 15, 8.0),
        'swap_used_pct':   (b['swap_used_pct'] + 5, 4.0),
        'disk_used_pct':   (b['disk_used_pct'] + 20, 10.0),
        'disk_read_rate':  (80.0, 35.0),
        'disk_write_rate': (90.0, 40.0),
        'net_in_bytes':    (b['net_in_bytes'] * 1.5, 2000.0),
        'net_out_bytes':   (b['net_out_bytes'] * 1.2, 1500.0),
    }


def _memory_leak_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Application memory leak — RAM usage creeps toward 100 %.

    Signature:
    - mem_used approaches 95 % over time
    - swap kicks in heavily (30-70 %) once RAM fills
    - CPU slightly elevated (GC pressure, page-fault handling)
    - disk I/O increases from swap activity
    """
    b = bl.means
    return {
        'cpu_user_pct':    (18.0, 8.0),
        'cpu_system_pct':  (8.0, 4.0),
        'cpu_iowait_pct':  (2.0, 1.5),
        'cpu_idle_pct':    (70.0, 10.0),
        'mem_used_pct':    (88.0, 5.0),
        'swap_used_pct':   (40.0, 15.0),
        'disk_used_pct':   (b['disk_used_pct'] + 2, 2.0),
        'disk_read_rate':  (8.0, 5.0),
        'disk_write_rate': (12.0, 6.0),
        'net_in_bytes':    (b['net_in_bytes'], max(b['net_in_bytes'] * 0.3, 500)),
        'net_out_bytes':   (b['net_out_bytes'], max(b['net_out_bytes'] * 0.3, 500)),
    }


def _fork_bomb_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Fork bomb — exponential process replication.

    Signature on a {spec.cpu_cores}-core system:
    - cpu_user ~48 %, cpu_system ~48 % (both near max from fork + scheduling)
    - Memory saturated (process structures fill RAM)
    - Swap maxes out (RAM exhausted)
    - Network drops (cannot process packets)
    - Disk I/O from swap thrashing
    """
    b = bl.means
    return {
        'cpu_user_pct':    (48.0, 5.0),
        'cpu_system_pct':  (48.0, 5.0),
        'cpu_iowait_pct':  (2.0, 1.5),
        'cpu_idle_pct':    (1.0, 0.8),
        'mem_used_pct':    (96.0, 2.0),
        'swap_used_pct':   (75.0, 15.0),
        'disk_used_pct':   (b['disk_used_pct'] + 3, 2.0),
        'disk_read_rate':  (15.0, 10.0),
        'disk_write_rate': (25.0, 12.0),
        'net_in_bytes':    (b['net_in_bytes'] * 0.3, 500.0),
        'net_out_bytes':   (b['net_out_bytes'] * 0.2, 300.0),
    }


def _brute_force_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """SSH / authentication brute force — repeated login attempts.

    Signature:
    - Rhythmic network bursts (login-attempt packets)
    - cpu_system moderate (PAM / crypto auth checking)
    - disk_write elevated (auth.log, fail2ban logging)
    - Everything else near normal
    """
    b = bl.means
    return {
        'cpu_user_pct':    (10.0, 6.0),
        'cpu_system_pct':  (15.0, 6.0),
        'cpu_iowait_pct':  (0.5, 0.4),
        'cpu_idle_pct':    (72.0, 10.0),
        'mem_used_pct':    (b['mem_used_pct'] + 5, 4.0),
        'swap_used_pct':   (b['swap_used_pct'] + 1, 2.0),
        'disk_used_pct':   (b['disk_used_pct'] + 0.5, 1.0),
        'disk_read_rate':  (8.0, 5.0),
        'disk_write_rate': (25.0, 15.0),
        'net_in_bytes':    (30_000.0, 15_000.0),
        'net_out_bytes':   (12_000.0, 6_000.0),
    }


def _disk_failure_profile(spec: SystemSpec, bl: BaselineProfile) -> Dict[str, Tuple[float, float]]:
    """Hardware disk failure — I/O errors, retries, timeouts.

    Signature:
    - cpu_iowait extreme (kernel waiting for broken disk)
    - disk_read / disk_write ERRATIC — very high std is the diagnostic key
    - disk_used often near full (failures common on aging, full disks)
    - cpu_system elevated (kernel retry logic)
    - Memory and network unaffected
    """
    b = bl.means
    return {
        'cpu_user_pct':    (8.0, 5.0),
        'cpu_system_pct':  (10.0, 5.0),
        'cpu_iowait_pct':  (55.0, 18.0),
        'cpu_idle_pct':    (25.0, 15.0),
        'mem_used_pct':    (b['mem_used_pct'] + 3, 5.0),
        'swap_used_pct':   (b['swap_used_pct'] + 2, 3.0),
        'disk_used_pct':   (90.0, 5.0),
        'disk_read_rate':  (20.0, 50.0),          # erratic: std >> mean
        'disk_write_rate': (15.0, 40.0),          # erratic: std >> mean
        'net_in_bytes':    (b['net_in_bytes'], max(b['net_in_bytes'] * 0.3, 500)),
        'net_out_bytes':   (b['net_out_bytes'], max(b['net_out_bytes'] * 0.3, 500)),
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
}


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
        ('cpu_user_pct', 'cpu_idle_pct'):   -0.99,   # almost deterministic inverse
        ('cpu_user_pct', 'cpu_system_pct'): -0.3,    # user eats system's share
    },
    'ddos_flood': {
        ('net_in_bytes',  'cpu_system_pct'): 0.85,   # softirq from packets
        ('net_in_bytes',  'net_out_bytes'):  0.70,   # RST/ICMP responses
        ('net_in_bytes',  'mem_used_pct'):   0.60,   # conntrack tables
    },
    'data_exfiltration': {
        ('disk_read_rate', 'net_out_bytes'):  0.80,  # read files → upload
        ('cpu_user_pct',   'disk_read_rate'): 0.50,  # compress while reading
        ('net_out_bytes',  'cpu_user_pct'):   0.60,  # TLS overhead
    },
    'ransomware': {
        ('disk_read_rate',  'disk_write_rate'): 0.90,  # read → encrypt → write
        ('cpu_iowait_pct',  'disk_read_rate'):  0.85,
        ('cpu_iowait_pct',  'disk_write_rate'): 0.85,
        ('cpu_user_pct',    'disk_read_rate'):  0.70,  # AES workload
        ('disk_used_pct',   'disk_write_rate'): 0.50,  # disk filling up
    },
    'memory_leak': {
        ('mem_used_pct',  'swap_used_pct'):   0.85,  # swap kicks in as RAM fills
        ('swap_used_pct', 'cpu_iowait_pct'):  0.60,  # swap ↔ I/O wait
        ('swap_used_pct', 'disk_write_rate'): 0.50,  # swap-out to disk
    },
    'fork_bomb': {
        ('cpu_user_pct',  'cpu_system_pct'): 0.50,   # both spike together
        ('mem_used_pct',  'swap_used_pct'):  0.90,   # memory exhaustion
        ('cpu_user_pct',  'mem_used_pct'):   0.70,   # processes consume both
        ('swap_used_pct', 'disk_write_rate'): 0.60,  # swap-out
    },
    'brute_force': {
        ('net_in_bytes',   'cpu_system_pct'):  0.70,  # auth processing
        ('net_in_bytes',   'disk_write_rate'): 0.60,  # logging each attempt
        ('cpu_system_pct', 'disk_write_rate'): 0.50,  # PAM + journal
    },
    'disk_failure': {
        ('cpu_iowait_pct',  'disk_read_rate'):  0.50,  # weakened: erratic disk
        ('cpu_iowait_pct',  'disk_write_rate'): 0.50,
        ('disk_read_rate',  'disk_write_rate'): 0.30,  # decorrelated (erratic)
    },
}


# ═══════════════════════════════════════════════════════════════════════
# Temporal Patterns
# ═══════════════════════════════════════════════════════════════════════

TEMPORAL_PATTERNS: Dict[str, Dict[str, str]] = {
    'normal':            {},
    'cryptominer':       {'cpu_user_pct': 'steady', 'cpu_idle_pct': 'steady'},
    'ddos_flood':        {
        'net_in_bytes': 'sudden_spike', 'net_out_bytes': 'sudden_spike',
        'cpu_system_pct': 'sudden_spike',
    },
    'data_exfiltration': {
        'net_out_bytes': 'ramp_up', 'disk_read_rate': 'ramp_up',
        'cpu_user_pct': 'ramp_up',
    },
    'ransomware':        {
        'disk_read_rate': 'ramp_up', 'disk_write_rate': 'ramp_up',
        'disk_used_pct': 'ramp_up', 'cpu_iowait_pct': 'ramp_up',
    },
    'memory_leak':       {'mem_used_pct': 'ramp_up', 'swap_used_pct': 'ramp_up'},
    'fork_bomb':         {
        'cpu_user_pct': 'sudden_spike', 'cpu_system_pct': 'sudden_spike',
        'mem_used_pct': 'sudden_spike', 'swap_used_pct': 'sudden_spike',
    },
    'brute_force':       {
        'net_in_bytes': 'oscillating', 'disk_write_rate': 'oscillating',
        'cpu_system_pct': 'oscillating',
    },
    'disk_failure':      {
        'cpu_iowait_pct': 'ramp_up',
        'disk_read_rate': 'oscillating', 'disk_write_rate': 'oscillating',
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

    # Fallback: real values from Ubuntu-quannh (zabbix_10k.csv)
    return SystemSpec(), BaselineProfile(
        means={
            'cpu_user_pct': 8.0, 'cpu_system_pct': 3.0,
            'cpu_iowait_pct': 0.05, 'cpu_idle_pct': 89.0,
            'mem_used_pct': 52.0, 'swap_used_pct': 3.0,
            'disk_used_pct': 33.0, 'disk_read_rate': 0.5,
            'disk_write_rate': 4.0, 'net_in_bytes': 3500.0,
            'net_out_bytes': 3500.0,
        },
        stds={
            'cpu_user_pct': 6.0, 'cpu_system_pct': 2.5,
            'cpu_iowait_pct': 0.08, 'cpu_idle_pct': 6.0,
            'mem_used_pct': 10.0, 'swap_used_pct': 4.0,
            'disk_used_pct': 2.0, 'disk_read_rate': 2.0,
            'disk_write_rate': 3.0, 'net_in_bytes': 3000.0,
            'net_out_bytes': 2000.0,
        },
    )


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
