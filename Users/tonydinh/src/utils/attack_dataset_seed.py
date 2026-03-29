"""
Attack Dataset Seeder — Generate labeled attack pattern data for XGBoost training.

Produces supervised training data with 9 classes (normal + 8 attack types).
Each attack has a known metric fingerprint at multiple intensity levels,
with temporal patterns and realistic noise.

Usage:
    from utils.attack_dataset_seed import generate_attack_dataset, ATTACK_TYPES

    df = generate_attack_dataset(
        samples_per_class=800,
        intensities=['mild', 'moderate', 'severe'],
        window_size=10,
        seed=42,
    )
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════════
# Attack Type Registry
# ══════════════════════════════════════════════════════════════════════

ATTACK_TYPES = [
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

# Feature columns (must match pipeline.config.feature_cols)
FEATURE_COLS = [
    'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
    'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
    'disk_read_rate', 'disk_write_rate', 'net_in_bytes', 'net_out_bytes',
]

# Intensity multipliers: scale anomalous ranges from mild → severe
INTENSITY_SCALES = {
    'mild':     0.6,
    'moderate': 1.0,
    'severe':   1.4,
}


# ══════════════════════════════════════════════════════════════════════
# Attack Profile Definitions
# ══════════════════════════════════════════════════════════════════════
# Each profile defines (base_mean, base_std) per feature.
# The generator applies intensity scaling + temporal patterns + noise.

def _normal_profile():
    """Baseline normal system behavior."""
    return {
        'cpu_user_pct':    (10.0, 5.0),
        'cpu_system_pct':  (4.0, 2.0),
        'cpu_iowait_pct':  (0.5, 0.3),
        'cpu_idle_pct':    (85.0, 5.0),
        'mem_used_pct':    (42.0, 8.0),
        'swap_used_pct':   (1.0, 1.0),
        'disk_used_pct':   (52.0, 3.0),
        'disk_read_rate':  (15.0, 10.0),
        'disk_write_rate': (8.0, 5.0),
        'net_in_bytes':    (2000.0, 1500.0),
        'net_out_bytes':   (800.0, 600.0),
    }


def _cryptominer_profile():
    """Sustained CPU saturation, near-zero idle, everything else normal."""
    return {
        'cpu_user_pct':    (95.0, 3.0),
        'cpu_system_pct':  (3.0, 1.5),
        'cpu_iowait_pct':  (0.3, 0.2),
        'cpu_idle_pct':    (1.5, 1.0),
        'mem_used_pct':    (55.0, 8.0),
        'swap_used_pct':   (2.0, 1.5),
        'disk_used_pct':   (52.0, 2.0),
        'disk_read_rate':  (5.0, 3.0),
        'disk_write_rate': (3.0, 2.0),
        'net_in_bytes':    (1500.0, 800.0),
        'net_out_bytes':   (600.0, 400.0),
    }


def _ddos_flood_profile():
    """Asymmetric traffic spike, CPU from packet processing."""
    return {
        'cpu_user_pct':    (45.0, 12.0),
        'cpu_system_pct':  (28.0, 8.0),
        'cpu_iowait_pct':  (1.0, 0.5),
        'cpu_idle_pct':    (20.0, 10.0),
        'mem_used_pct':    (60.0, 10.0),
        'swap_used_pct':   (3.0, 2.0),
        'disk_used_pct':   (52.0, 2.0),
        'disk_read_rate':  (10.0, 5.0),
        'disk_write_rate': (20.0, 10.0),
        'net_in_bytes':    (1_200_000.0, 400_000.0),
        'net_out_bytes':   (500_000.0, 200_000.0),
    }


def _data_exfiltration_profile():
    """Outbound traffic >> inbound, disk reads (scanning files)."""
    return {
        'cpu_user_pct':    (25.0, 8.0),
        'cpu_system_pct':  (15.0, 5.0),
        'cpu_iowait_pct':  (3.0, 2.0),
        'cpu_idle_pct':    (50.0, 10.0),
        'mem_used_pct':    (55.0, 8.0),
        'swap_used_pct':   (2.0, 1.0),
        'disk_used_pct':   (53.0, 3.0),
        'disk_read_rate':  (800.0, 300.0),
        'disk_write_rate': (15.0, 8.0),
        'net_in_bytes':    (3000.0, 1500.0),
        'net_out_bytes':   (900_000.0, 350_000.0),
    }


def _ransomware_profile():
    """Massive disk I/O (encrypt), iowait explosion, disk usage climbing."""
    return {
        'cpu_user_pct':    (55.0, 12.0),
        'cpu_system_pct':  (20.0, 6.0),
        'cpu_iowait_pct':  (38.0, 10.0),
        'cpu_idle_pct':    (8.0, 4.0),
        'mem_used_pct':    (72.0, 10.0),
        'swap_used_pct':   (8.0, 5.0),
        'disk_used_pct':   (78.0, 8.0),
        'disk_read_rate':  (2000.0, 600.0),
        'disk_write_rate': (2500.0, 700.0),
        'net_in_bytes':    (2000.0, 1000.0),
        'net_out_bytes':   (1000.0, 500.0),
    }


def _memory_leak_profile():
    """Memory creeps up over time window, swap kicks in."""
    return {
        'cpu_user_pct':    (30.0, 8.0),
        'cpu_system_pct':  (12.0, 5.0),
        'cpu_iowait_pct':  (1.0, 0.8),
        'cpu_idle_pct':    (52.0, 8.0),
        'mem_used_pct':    (88.0, 6.0),
        'swap_used_pct':   (35.0, 15.0),
        'disk_used_pct':   (53.0, 2.0),
        'disk_read_rate':  (20.0, 10.0),
        'disk_write_rate': (15.0, 8.0),
        'net_in_bytes':    (2000.0, 1000.0),
        'net_out_bytes':   (800.0, 500.0),
    }


def _fork_bomb_profile():
    """CPU+memory both spike suddenly, system becomes unresponsive."""
    return {
        'cpu_user_pct':    (98.0, 1.5),
        'cpu_system_pct':  (40.0, 8.0),
        'cpu_iowait_pct':  (1.0, 0.5),
        'cpu_idle_pct':    (0.5, 0.3),
        'mem_used_pct':    (95.0, 3.0),
        'swap_used_pct':   (60.0, 15.0),
        'disk_used_pct':   (53.0, 2.0),
        'disk_read_rate':  (40.0, 20.0),
        'disk_write_rate': (30.0, 15.0),
        'net_in_bytes':    (1000.0, 500.0),
        'net_out_bytes':   (500.0, 300.0),
    }


def _brute_force_profile():
    """Rhythmic pattern — repeated auth attempts visible in net + disk."""
    return {
        'cpu_user_pct':    (18.0, 8.0),
        'cpu_system_pct':  (22.0, 7.0),
        'cpu_iowait_pct':  (0.8, 0.5),
        'cpu_idle_pct':    (52.0, 10.0),
        'mem_used_pct':    (48.0, 6.0),
        'swap_used_pct':   (2.0, 1.0),
        'disk_used_pct':   (52.0, 2.0),
        'disk_read_rate':  (50.0, 30.0),
        'disk_write_rate': (80.0, 40.0),
        'net_in_bytes':    (40_000.0, 20_000.0),
        'net_out_bytes':   (15_000.0, 8_000.0),
    }


def _disk_failure_profile():
    """Extreme iowait, inconsistent disk speeds, high disk_used."""
    return {
        'cpu_user_pct':    (15.0, 5.0),
        'cpu_system_pct':  (10.0, 4.0),
        'cpu_iowait_pct':  (70.0, 15.0),
        'cpu_idle_pct':    (12.0, 6.0),
        'mem_used_pct':    (50.0, 8.0),
        'swap_used_pct':   (3.0, 2.0),
        'disk_used_pct':   (95.0, 3.0),
        'disk_read_rate':  (500.0, 800.0),   # erratic — high std
        'disk_write_rate': (300.0, 600.0),   # erratic — high std
        'net_in_bytes':    (2000.0, 1000.0),
        'net_out_bytes':   (800.0, 500.0),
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


# ══════════════════════════════════════════════════════════════════════
# Temporal Pattern Generators
# ══════════════════════════════════════════════════════════════════════

def _apply_temporal_pattern(values: np.ndarray, pattern: str, rng: np.random.Generator) -> np.ndarray:
    """Apply a temporal evolution pattern to a feature's time series."""
    n = len(values)
    if pattern == 'steady':
        return values
    elif pattern == 'ramp_up':
        # Gradual increase over the window
        ramp = np.linspace(0.3, 1.0, n)
        return values * ramp
    elif pattern == 'sudden_spike':
        # Normal then sudden jump at ~30% mark
        onset = max(1, n // 3)
        scale = np.ones(n)
        scale[:onset] = 0.2
        return values * scale
    elif pattern == 'oscillating':
        # Periodic bursts (e.g., brute force auth attempts)
        phase = rng.uniform(0, 2 * np.pi)
        osc = 0.5 + 0.5 * np.sin(np.linspace(phase, phase + 4 * np.pi, n))
        return values * osc
    elif pattern == 'ramp_down':
        ramp = np.linspace(1.0, 0.3, n)
        return values * ramp
    else:
        return values


# Attack-specific temporal patterns (which features should evolve over time)
TEMPORAL_PATTERNS = {
    'normal':            {},
    'cryptominer':       {'cpu_user_pct': 'steady', 'cpu_idle_pct': 'steady'},
    'ddos_flood':        {'net_in_bytes': 'sudden_spike', 'net_out_bytes': 'sudden_spike'},
    'data_exfiltration': {'net_out_bytes': 'ramp_up', 'disk_read_rate': 'ramp_up'},
    'ransomware':        {'disk_read_rate': 'ramp_up', 'disk_write_rate': 'ramp_up',
                          'disk_used_pct': 'ramp_up', 'cpu_iowait_pct': 'ramp_up'},
    'memory_leak':       {'mem_used_pct': 'ramp_up', 'swap_used_pct': 'ramp_up'},
    'fork_bomb':         {'cpu_user_pct': 'sudden_spike', 'mem_used_pct': 'sudden_spike',
                          'swap_used_pct': 'sudden_spike'},
    'brute_force':       {'net_in_bytes': 'oscillating', 'disk_write_rate': 'oscillating',
                          'cpu_system_pct': 'oscillating'},
    'disk_failure':      {'cpu_iowait_pct': 'ramp_up', 'disk_read_rate': 'oscillating',
                          'disk_write_rate': 'oscillating'},
}


# ══════════════════════════════════════════════════════════════════════
# Core Generation Functions
# ══════════════════════════════════════════════════════════════════════

def generate_attack_windows(
    attack_type: str,
    n_windows: int,
    window_size: int = 10,
    intensity: str = 'moderate',
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate sliding-window-shaped data for a single attack type.

    Parameters
    ----------
    attack_type : str
        One of ATTACK_TYPES.
    n_windows : int
        Number of (window_size, n_features) windows to generate.
    window_size : int
        Timesteps per window.
    intensity : str
        One of 'mild', 'moderate', 'severe'.
    rng : np.random.Generator, optional
        Random state for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_windows, window_size, n_features)
    labels : np.ndarray, shape (n_windows,) — integer class labels
    """
    if rng is None:
        rng = np.random.default_rng()

    if attack_type not in ATTACK_PROFILES:
        raise ValueError(f"Unknown attack: {attack_type}. Available: {list(ATTACK_PROFILES.keys())}")

    profile_fn = ATTACK_PROFILES[attack_type]
    profile = profile_fn()
    scale = INTENSITY_SCALES.get(intensity, 1.0)
    patterns = TEMPORAL_PATTERNS.get(attack_type, {})
    label_idx = ATTACK_TYPES.index(attack_type)

    n_features = len(FEATURE_COLS)
    X = np.zeros((n_windows, window_size, n_features))

    # Feature bounds (physical limits)
    pct_features = {'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
                    'mem_used_pct', 'swap_used_pct', 'disk_used_pct'}

    for w in range(n_windows):
        for j, feat in enumerate(FEATURE_COLS):
            base_mean, base_std = profile[feat]

            # Apply intensity scaling to anomalous deviation from normal
            if attack_type != 'normal':
                normal_mean = _normal_profile()[feat][0]
                deviation = base_mean - normal_mean
                effective_mean = normal_mean + deviation * scale
            else:
                effective_mean = base_mean

            effective_std = base_std * (0.8 + 0.4 * scale)

            # Generate with AR(1) temporal correlation
            ar_coeff = rng.uniform(0.3, 0.7)
            noise = rng.normal(0, effective_std, window_size)
            values = np.zeros(window_size)
            values[0] = effective_mean + noise[0]
            for t in range(1, window_size):
                values[t] = effective_mean + ar_coeff * (values[t-1] - effective_mean) + (1 - ar_coeff) * noise[t]

            # Apply temporal pattern
            pattern_type = patterns.get(feat, 'steady')
            values = _apply_temporal_pattern(values, pattern_type, rng)

            # Clip to valid ranges
            if feat in pct_features:
                values = np.clip(values, 0.0, 100.0)
            else:
                values = np.clip(values, 0.0, None)

            X[w, :, j] = values

    labels = np.full(n_windows, label_idx, dtype=np.int64)
    return X, labels


def generate_attack_dataset(
    samples_per_class: int = 800,
    intensities: Optional[List[str]] = None,
    window_size: int = 10,
    seed: int = 42,
    attack_types: Optional[List[str]] = None,
) -> Dict:
    """
    Generate the full labeled dataset for XGBoost training.

    Parameters
    ----------
    samples_per_class : int
        Total windows per class (split across intensities).
    intensities : list of str, optional
        Intensity levels. Default: ['mild', 'moderate', 'severe'].
    window_size : int
        Timesteps per window.
    seed : int
        Random seed for reproducibility.
    attack_types : list of str, optional
        Subset of ATTACK_TYPES to generate. Default: all.

    Returns
    -------
    dict with keys:
        'X': np.ndarray (n_total, window_size, n_features)
        'labels': np.ndarray (n_total,) — integer labels
        'label_names': np.ndarray (n_total,) — string labels
        'intensities': np.ndarray (n_total,) — intensity level per sample
        'attack_types': list — ordered list of class names
        'feature_cols': list — feature column names
    """
    if intensities is None:
        intensities = ['mild', 'moderate', 'severe']
    if attack_types is None:
        attack_types = ATTACK_TYPES

    rng = np.random.default_rng(seed)
    samples_per_intensity = samples_per_class // len(intensities)
    remainder = samples_per_class - samples_per_intensity * len(intensities)

    all_X = []
    all_labels = []
    all_names = []
    all_intensities = []

    for attack in attack_types:
        for i, intensity in enumerate(intensities):
            # Distribute remainder to first intensity level
            n = samples_per_intensity + (remainder if i == 0 else 0)

            X, labels = generate_attack_windows(
                attack_type=attack,
                n_windows=n,
                window_size=window_size,
                intensity=intensity if attack != 'normal' else 'moderate',
                rng=rng,
            )
            all_X.append(X)
            all_labels.append(labels)
            all_names.extend([attack] * n)
            all_intensities.extend([intensity] * n)

    X_all = np.concatenate(all_X, axis=0)
    labels_all = np.concatenate(all_labels, axis=0)

    # Shuffle
    idx = rng.permutation(len(X_all))
    X_all = X_all[idx]
    labels_all = labels_all[idx]
    names_arr = np.array(all_names)[idx]
    intensities_arr = np.array(all_intensities)[idx]

    return {
        'X': X_all,
        'labels': labels_all,
        'label_names': names_arr,
        'intensities': intensities_arr,
        'attack_types': attack_types,
        'feature_cols': FEATURE_COLS,
    }


def get_attack_summary() -> pd.DataFrame:
    """Return a summary table of attack types and their key metric signatures."""
    rows = []
    for attack in ATTACK_TYPES:
        profile = ATTACK_PROFILES[attack]()
        row = {'attack_type': attack}
        for feat in FEATURE_COLS:
            mean, std = profile[feat]
            row[f'{feat}_mean'] = mean
        rows.append(row)
    return pd.DataFrame(rows).set_index('attack_type')
