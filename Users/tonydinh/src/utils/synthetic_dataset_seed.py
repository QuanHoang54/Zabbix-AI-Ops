"""
Synthetic Zabbix Dataset Seeding Module

This module provides a complete interface for generating synthetic Zabbix monitoring data,
including user activity generators, daily schedule composition, and data seeding pipelines.

Classes & Functions:
--------------------
- SyntheticDataGenerator: Main class for coordinating synthetic data generation
- create_base_dataframe(): Create empty baseline DataFrame
- seed_data_update_user_activities(): Inject synthetic activities into stale data rows
- ActivityFactory: Factory for creating specific activity patterns
- DailyScheduleComposer: Compose realistic daily user activity schedules

Example Usage:
--------------
    from utils.synthetic_dataset_seed import SyntheticDataGenerator, create_base_dataframe
    
    # Create empty base
    df_base = create_base_dataframe(num_days=139, start="2024-01-01")
    
    # Seed with synthetic data
    gen = SyntheticDataGenerator()
    df_seeded = gen.seed_all(df_base, profile='developer')
    
    # Or seed only stale rows
    df_seeded = gen.seed_stale_rows(df_base)
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional, Callable


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

MEM_TOTAL = 4 * 1024 * 1024 * 1024                    # 4 GB
SWAP_TOTAL = 2 * 1024 * 1024 * 1024                   # 2 GB
DISK_TOTAL_USED_BASE = 14589000000.0                  # ~13.6 GB baseline
DISK_TOTAL = DISK_TOTAL_USED_BASE / 0.7535            # ~19.36 GB total partition

# Compute derive constants from realistic baselines dataset
def compute_derived_constants(df_zabbix: pd.DataFrame):
      """Compute derived constants from realistic baselines dataset."""
      mem_total = df_zabbix['mem_total_bytes'].median()
      swap_total = df_zabbix['swap_total_bytes'].median()
      disk_total = df_zabbix['disk_used_bytes'].max() / (df_zabbix['disk_used_pct'].max() / 100.0)
      # Assign to global constants
      global MEM_TOTAL, SWAP_TOTAL, DISK_TOTAL
      MEM_TOTAL = mem_total
      SWAP_TOTAL = swap_total
      DISK_TOTAL = disk_total
      DISK_TOTAL_USED_BASE = DISK_TOTAL * 0.7535
      

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _correlation_noise(center: float, std: float, n: int, low: Optional[float] = None, 
                       high: Optional[float] = None, autocorr: float = 0.7) -> np.ndarray:
    """Generate temporally-correlated noise using AR(1) process."""
    vals = np.zeros(n)
    vals[0] = np.random.normal(center, std)
    for i in range(1, n):
        vals[i] = autocorr * vals[i-1] + (1 - autocorr) * np.random.normal(center, std)
    if low is not None:
        vals = np.clip(vals, low, high)
    return vals


def _with_rare_spikes(base_values: np.ndarray, spike_prob: float = 0.04, 
                      spike_range: Tuple[float, float] = (200, 1700)) -> np.ndarray:
    """Overlay rare high-value spikes onto a baseline signal."""
    data = np.asarray(base_values, dtype=float).copy()
    mask = np.random.random(len(data)) < spike_prob
    if mask.any():
        data[mask] = np.random.uniform(spike_range[0], spike_range[1], mask.sum())
    return data


def _safe_cpu(cpu_user: np.ndarray, cpu_system: np.ndarray, 
              cpu_iowait: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ensure CPU percentages are valid: each >=0, sum <=100, and compute idle."""
    cpu_user = np.clip(np.asarray(cpu_user, dtype=float), 0, 100)
    cpu_system = np.clip(np.asarray(cpu_system, dtype=float), 0, 100)
    cpu_iowait = np.clip(np.asarray(cpu_iowait, dtype=float), 0, 100)
    total = cpu_user + cpu_system + cpu_iowait
    over = total > 100
    if over.any():
        scale = 100.0 / total[over]
        cpu_user[over] *= scale
        cpu_system[over] *= scale
        cpu_iowait[over] *= scale
    cpu_idle = np.clip(100.0 - cpu_user - cpu_system - cpu_iowait, 0, 100)
    return cpu_user, cpu_system, cpu_iowait, cpu_idle


def _make_df(cpu_user: np.ndarray, cpu_system: np.ndarray, cpu_iowait: np.ndarray,
             mem_avail: np.ndarray, swap_free: np.ndarray, disk_pct: np.ndarray,
             disk_read: np.ndarray, disk_write: np.ndarray, net_in: np.ndarray,
             net_out: np.ndarray, phase: str) -> pd.DataFrame:
    """Build standardized DataFrame from raw metric arrays."""
    cpu_user, cpu_system, cpu_iowait, cpu_idle = _safe_cpu(cpu_user, cpu_system, cpu_iowait)
    disk_used = (np.asarray(disk_pct, dtype=float) / 100.0) * DISK_TOTAL
    return pd.DataFrame({
        'cpu_user_pct':        cpu_user,
        'cpu_system_pct':      cpu_system,
        'cpu_iowait_pct':      cpu_iowait,
        'cpu_idle_pct':        cpu_idle,
        'mem_available_bytes': np.asarray(mem_avail, dtype=float),
        'mem_total_bytes':     MEM_TOTAL,
        'swap_free_bytes':     np.asarray(swap_free, dtype=float),
        'swap_total_bytes':    SWAP_TOTAL,
        'disk_used_pct':       np.asarray(disk_pct, dtype=float),
        'disk_used_bytes':     disk_used,
        'disk_read_rate':      np.asarray(disk_read, dtype=float),
        'disk_write_rate':     np.asarray(disk_write, dtype=float),
        'net_in_bytes':        np.asarray(net_in, dtype=float),
        'net_out_bytes':       np.asarray(net_out, dtype=float),
        'phase':               phase,
    })


# ══════════════════════════════════════════════════════════════════════════════
# ACTIVITY GENERATORS - Normal User Behaviors
# ══════════════════════════════════════════════════════════════════════════════

def gen_idle_background(n: int) -> pd.DataFrame:
    """Generate idle/background system activity."""
    cpu_user = _correlation_noise(2.0, 1.0, n, 0, 8)
    cpu_system = _correlation_noise(1.2, 0.7, n, 0, 4)  # Reduced from 1.5 to lower overall cpu_system
    cpu_iowait = _correlation_noise(0.01, 0.01, n, 0, 0.15)
    # Reduced mem_avail center to 2.6GB (more realistic "idle" with background processes)
    mem_avail = _correlation_noise(2.6e9, 450e6, n, 1.0e9, MEM_TOTAL * 0.95, autocorr=0.95)
    swap_free = _correlation_noise(SWAP_TOTAL * 0.92, 80e6, n, SWAP_TOTAL * 0.7, SWAP_TOTAL, autocorr=0.95)
    disk_pct = _correlation_noise(50, 12, n, 25, 85, autocorr=0.97)
    disk_read = _correlation_noise(1.0, 1.0, n, 0, 6)
    disk_write = _correlation_noise(8.0, 4.0, n, 0.5, 20)  # Increased from 5.0 for more write activity
    net_in = _correlation_noise(2000, 900, n, 400, 7000)  # Reduced from 2500 to lower net_in
    net_out = _correlation_noise(2000, 750, n, 400, 5500)
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'IDLE_BACKGROUND')


def gen_user_login(n: int = 5) -> pd.DataFrame:
    """Generate user login activity with CPU/IO spikes during authentication."""
    n = max(n, 3)
    decay = np.exp(-np.linspace(0, 3, n))
    cpu_user = 20 * decay + _correlation_noise(5, 3, n, 1, 40)
    cpu_system = 18 * decay + _correlation_noise(4, 3, n, 1, 35)  # Reduced from 30 to lower cpu_system
    cpu_iowait = 0.3 * decay + _correlation_noise(0.02, 0.02, n, 0, 0.5)
    # Lower mem_avail after login (more services loaded)
    mem_avail = 2.4e9 - 350e6 * decay + _correlation_noise(0, 120e6, n)
    mem_avail = np.clip(mem_avail, 0.9e9, 3.5e9)
    swap_free = _correlation_noise(SWAP_TOTAL * 0.82, 150e6, n, SWAP_TOTAL * 0.4, SWAP_TOTAL, autocorr=0.9)
    disk_pct = _correlation_noise(55, 10, n, 25, 85, autocorr=0.95)
    disk_read = 15 * decay + _correlation_noise(1, 3, n, 0, 80)
    disk_write = 12 * decay + _correlation_noise(3, 3, n, 0, 40)  # Increased from 8 for more disk activity
    net_in = 45000 * decay + _correlation_noise(4000, 3500, n, 500, 400000)  # Reduced from 60000
    net_out = 8000 * decay + _correlation_noise(2000, 1200, n, 400, 30000)
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'USER_LOGIN')


def gen_browsing_coding(n: int) -> pd.DataFrame:
    """
    Generate browsing/coding activity with realistic patterns:
    - Browsing: moderate CPU (20-35%), high RAM usage (from JavaScript execution)
    - Coding: low CPU when editing, periodic compilation spikes (70-95% CPU)
    - High RAM usage throughout (IDE + browser + compilation)
    """
    # Base CPU: moderate for browsing/editing, with compilation awareness
    cpu_user = _correlation_noise(30, 10, n, 5, 50)
    cpu_system = _correlation_noise(7, 4, n, 2, 25)
    
    # Add periodic compilation spikes (every ~15-40 timesteps, lasting 2-4 timesteps)
    compile_prob = 0.08  # ~8% chance each timestep could be start of compile
    compile_indices = np.where(np.random.random(n) < compile_prob)[0]
    for idx in compile_indices:
        if idx + 4 < n:  # Ensure room for spike
            spike_duration = np.random.randint(2, 5)  # 2-4 minute compilation
            spike_intensity = np.random.uniform(0.6, 0.95)  # 60-95% CPU during compile
            for offset in range(spike_duration):
                if idx + offset < n:
                    cpu_user[idx + offset] = np.random.uniform(65, 95)
                    cpu_system[idx + offset] = np.random.uniform(8, 20)
    
    cpu_iowait = _correlation_noise(0.05, 0.08, n, 0, 2)
    
    # High RAM usage: browsers + IDE + compilation objects
    # Target: ~1.6-1.8GB available (meaning 2.2-2.4GB used on 4GB system)
    mem_avail = _correlation_noise(1.7e9, 400e6, n, 0.7e9, 2.5e9, autocorr=0.93)
    swap_free = _correlation_noise(SWAP_TOTAL * 0.70, 280e6, n, SWAP_TOTAL * 0.15, SWAP_TOTAL, autocorr=0.93)
    
    disk_pct = _correlation_noise(55, 12, n, 28, 88, autocorr=0.97)
    disk_read = _correlation_noise(6, 8, n, 0, 100)
    disk_write = _correlation_noise(25, 18, n, 0.5, 180)  # More writes from compilation output
    
    # Network: browsing generates traffic, coding less so
    net_in = _correlation_noise(65000, 80000, n, 1200, 2500000, autocorr=0.8)
    net_out = _correlation_noise(4500, 4500, n, 500, 55000)
    
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'BROWSING_CODING')


def gen_package_update(n: int = 8) -> pd.DataFrame:
    """Generate package update activity with download and install phases."""
    n = max(n, 5)
    progress = np.linspace(0, 1, n)
    download_mask = progress < 0.5
    install_mask = ~download_mask
    cpu_user = _correlation_noise(15, 7, n, 2, 45)
    # Reduced cpu_system during install phase from 35 to 25
    cpu_system = np.where(install_mask, _correlation_noise(25, 12, n, 8, 55), 
                          _correlation_noise(9, 4, n, 2, 22))
    cpu_iowait = np.where(install_mask, _correlation_noise(0.5, 0.5, n, 0, 5),
                          _correlation_noise(0.08, 0.08, n, 0, 1))
    mem_avail = _correlation_noise(2.2e9, 600e6, n, 0.5e9, 7.0e9, autocorr=0.9)
    swap_free = _correlation_noise(SWAP_TOTAL * 0.55, 350e6, n, SWAP_TOTAL * 0.05, SWAP_TOTAL, autocorr=0.9)
    disk_pct_base = 50 + progress * 18 + _correlation_noise(0, 4, n)
    disk_pct = np.clip(disk_pct_base, 25, 98)
    disk_read = np.where(install_mask, _correlation_noise(15, 18, n, 0, 200),
                         _correlation_noise(3, 4, n, 0, 30))
    disk_write = np.where(install_mask, _correlation_noise(40, 40, n, 5, 500),
                          _correlation_noise(8, 6, n, 1, 35))
    net_in = np.where(download_mask, _correlation_noise(4000000, 4000000, n, 50000, 25000000),
                      _correlation_noise(10000, 8000, n, 1000, 80000))
    net_out = _correlation_noise(5000, 4000, n, 500, 30000)
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'PACKAGE_UPDATE')


def gen_file_operations(n: int = 6) -> pd.DataFrame:
    """Generate file operations activity with disk I/O spikes."""
    n = max(n, 3)
    cpu_user = _correlation_noise(22, 12, n, 3, 55)
    cpu_system = _correlation_noise(10, 6, n, 2, 30)  # Reduced from 14 to lower cpu_system
    cpu_iowait = _correlation_noise(0.8, 0.8, n, 0, 10)
    mem_avail = _correlation_noise(2.4e9, 600e6, n, 0.5e9, 7.0e9, autocorr=0.92)
    swap_free = _correlation_noise(SWAP_TOTAL * 0.55, 350e6, n, SWAP_TOTAL * 0.05, SWAP_TOTAL, autocorr=0.92)
    disk_pct = _correlation_noise(60, 14, n, 28, 100, autocorr=0.95)
    disk_read = _with_rare_spikes(_correlation_noise(10, 15, n, 0, 80), spike_prob=0.03, spike_range=(80, 550))
    disk_write = _with_rare_spikes(_correlation_noise(15, 18, n, 1, 100), spike_prob=0.03, spike_range=(80, 600))
    net_in = _correlation_noise(6000, 5000, n, 500, 40000)
    net_out = _correlation_noise(3500, 2500, n, 500, 20000)
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'FILE_OPERATIONS')


def gen_logout_cooldown(n: int = 4) -> pd.DataFrame:
    """Generate logout cooldown activity as system settles down."""
    n = max(n, 2)
    decay = np.linspace(1, 0, n)
    cpu_user = 14 * decay + _correlation_noise(2, 1, n, 0.5, 20)
    cpu_system = 8 * decay + _correlation_noise(1.2, 0.8, n, 0.5, 12)  # Reduced from 12 to lower cpu_system
    cpu_iowait = 0.15 * decay + _correlation_noise(0.01, 0.01, n, 0, 0.3)
    # Memory recovery: transitions from active (~1.8GB avail) back to idle (~2.5GB avail)
    mem_avail = 1.8e9 + 700e6 * (1 - decay) + _correlation_noise(0, 120e6, n)
    mem_avail = np.clip(mem_avail, 1.0e9, 3.2e9)
    swap_free = (SWAP_TOTAL * 0.65 + SWAP_TOTAL * 0.3 * (1 - decay) + _correlation_noise(0, 50e6, n))
    swap_free = np.clip(swap_free, SWAP_TOTAL * 0.4, SWAP_TOTAL)
    disk_pct = _correlation_noise(55, 10, n, 25, 85, autocorr=0.95)
    disk_read = _correlation_noise(0.3, 0.5, n, 0, 5)
    disk_write = 6 * decay + _correlation_noise(1.5, 1.5, n, 0.5, 12)
    net_in = 10000 * decay + _correlation_noise(2500, 1500, n, 400, 25000)
    net_out = 6000 * decay + _correlation_noise(1800, 1000, n, 400, 15000)
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'LOGOUT_COOLDOWN')


def gen_backup_rsync(n: int = 15) -> pd.DataFrame:
    """Generate backup/rsync activity with sustained disk and network usage."""
    n = max(n, 5)
    cpu_user = _correlation_noise(8, 4, n, 1, 25, autocorr=0.8)
    cpu_system = _correlation_noise(8, 5, n, 2, 24, autocorr=0.8)  # Reduced from 12 to lower cpu_system
    cpu_iowait = _correlation_noise(0.5, 0.5, n, 0, 5, autocorr=0.7)
    # Increased memory usage for backup buffers
    mem_avail = _correlation_noise(1.8e9, 450e6, n, 0.8e9, 2.8e9, autocorr=0.9)
    swap_free = _correlation_noise(SWAP_TOTAL * 0.80, 150e6, n, SWAP_TOTAL * 0.4, SWAP_TOTAL, autocorr=0.9)
    disk_pct = _correlation_noise(55, 12, n, 28, 85, autocorr=0.95)
    disk_read = _with_rare_spikes(_correlation_noise(8, 12, n, 1, 80, autocorr=0.75),
                                  spike_prob=0.025, spike_range=(60, 400))
    disk_write = _correlation_noise(8, 6, n, 0, 35, autocorr=0.7)
    net_in = _correlation_noise(6000, 4000, n, 500, 25000, autocorr=0.8)
    net_out = _correlation_noise(50000, 40000, n, 5000, 170000, autocorr=0.8)
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'BACKUP_RSYNC')


def gen_heavy_compute(n: int = 20) -> pd.DataFrame:
    """Generate heavy compute activity with sustained high CPU and high RAM usage."""
    n = max(n, 5)
    cpu_user = _correlation_noise(62, 18, n, 25, 99, autocorr=0.85)
    cpu_system = _correlation_noise(12, 7, n, 3, 40, autocorr=0.85)  # Reduced from 18 to lower cpu_system
    cpu_iowait = _correlation_noise(0.3, 0.5, n, 0, 12, autocorr=0.7)
    # Increased memory usage (lower available): heavy compute loads data into RAM
    mem_avail = _correlation_noise(0.55e9, 300e6, n, 0.15e9, 2.2e9, autocorr=0.92)
    swap_free = _correlation_noise(SWAP_TOTAL * 0.25, 400e6, n, 0, SWAP_TOTAL * 0.7, autocorr=0.92)
    disk_pct = _correlation_noise(68, 16, n, 30, 100, autocorr=0.95)
    disk_read = _with_rare_spikes(_correlation_noise(8, 12, n, 0, 60, autocorr=0.7),
                                  spike_prob=0.025, spike_range=(100, 600))
    disk_write = _with_rare_spikes(_correlation_noise(12, 15, n, 0, 60, autocorr=0.7),
                                   spike_prob=0.025, spike_range=(100, 600))
    net_in = _correlation_noise(70000, 100000, n, 2000, 5000000, autocorr=0.8)
    net_out = _correlation_noise(8000, 8000, n, 1500, 60000)
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'HEAVY_COMPUTE')


def gen_large_download(n: int = 10) -> pd.DataFrame:
    """Generate large download activity with high network inbound traffic."""
    n = max(n, 3)
    cpu_user = _correlation_noise(14, 7, n, 3, 40)
    cpu_system = _correlation_noise(7, 4, n, 2, 22)  # Reduced from 9 to lower cpu_system
    cpu_iowait = _correlation_noise(0.15, 0.2, n, 0, 3)
    # Lower mem_avail for download buffers
    mem_avail = _correlation_noise(1.9e9, 450e6, n, 0.6e9, 2.8e9, autocorr=0.92)
    swap_free = _correlation_noise(SWAP_TOTAL * 0.65, 250e6, n, SWAP_TOTAL * 0.15, SWAP_TOTAL, autocorr=0.92)
    disk_pct = _correlation_noise(58, 12, n, 28, 92, autocorr=0.95)
    disk_read = _correlation_noise(1.5, 3, n, 0, 25)
    disk_write = _correlation_noise(35, 32, n, 3, 320)  # Increased from 30 for writing downloads
    # Reduced net_in slightly to better match real dataset
    net_in = _correlation_noise(5000000, 5500000, n, 400000, 28000000, autocorr=0.85)
    net_out = _correlation_noise(4500, 3500, n, 1500, 30000)
    return _make_df(cpu_user, cpu_system, cpu_iowait, mem_avail, swap_free, disk_pct,
                    disk_read, disk_write, net_in, net_out, 'LARGE_DOWNLOAD')


# ══════════════════════════════════════════════════════════════════════════════
# USER PROFILES & ACTIVITY REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

USER_PROFILES: Dict[str, Dict] = {
    'developer': {
        'work_hours': (8, 20),
        'sessions_per_day': (3, 5),
        'activity_weights': {
            'BROWSING_CODING': 55,
            'HEAVY_COMPUTE': 20,
            'FILE_OPERATIONS': 15,
            'PACKAGE_UPDATE': 5,
            'IDLE_BACKGROUND': 8,
        },
        'session_length_range': (90, 480),
        'idle_day_ratio': 0.05,
        'morning_idle_range': (20, 90),
        'evening_idle_range': (20, 60),
        'logout_probability': 0.60,
        'inter_session_idle_range': (10, 40),
    },
    'sysadmin': {
        'work_hours': (6, 18),
        'sessions_per_day': (4, 7),
        'activity_weights': {
            'BACKUP_RSYNC': 30,
            'PACKAGE_UPDATE': 25,
            'BROWSING_CODING': 20,
            'FILE_OPERATIONS': 10,
            'HEAVY_COMPUTE': 10,
            'IDLE_BACKGROUND': 8,
        },
        'session_length_range': (15, 120),
        'idle_day_ratio': 0.03,
        'morning_idle_range': (15, 60),
        'evening_idle_range': (15, 60),
        'logout_probability': 0.80,
        'inter_session_idle_range': (8, 35),
    },
    'power_user': {
        'work_hours': (7, 22),
        'sessions_per_day': (3, 6),
        'activity_weights': {
            'HEAVY_COMPUTE': 40,
            'BROWSING_CODING': 25,
            'LARGE_DOWNLOAD': 15,
            'FILE_OPERATIONS': 10,
            'PACKAGE_UPDATE': 5,
            'IDLE_BACKGROUND': 5,
        },
        'session_length_range': (120, 600),
        'idle_day_ratio': 0.04,
        'morning_idle_range': (15, 60),
        'evening_idle_range': (15, 60),
        'logout_probability': 0.50,
        'inter_session_idle_range': (8, 30),
    },
    'light_user': {
        'work_hours': (9, 20),
        'sessions_per_day': (2, 3),
        'activity_weights': {
            'BROWSING_CODING': 55,
            'FILE_OPERATIONS': 10,
            'LARGE_DOWNLOAD': 8,
            'IDLE_BACKGROUND': 20,
        },
        'session_length_range': (30, 180),
        'idle_day_ratio': 0.12,
        'morning_idle_range': (60, 180),
        'evening_idle_range': (60, 150),
        'logout_probability': 0.55,
        'inter_session_idle_range': (20, 80),
    },
}

ACTIVITY_GENERATORS: Dict[str, Callable] = {
    'IDLE_BACKGROUND': gen_idle_background,
    'USER_LOGIN': gen_user_login,
    'BROWSING_CODING': gen_browsing_coding,
    'PACKAGE_UPDATE': gen_package_update,
    'FILE_OPERATIONS': gen_file_operations,
    'LOGOUT_COOLDOWN': gen_logout_cooldown,
    'BACKUP_RSYNC': gen_backup_rsync,
    'HEAVY_COMPUTE': gen_heavy_compute,
    'LARGE_DOWNLOAD': gen_large_download,
}


# ══════════════════════════════════════════════════════════════════════════════
# MICRO-BURST INJECTION
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_BURST_CONFIG: Dict = {
    'columns': [
        'cpu_user_pct', 'cpu_system_pct', 'disk_read_rate',
        'disk_write_rate', 'net_in_bytes', 'net_out_bytes'
    ],
    'burst_prob': 0.03,
    'magnitude_range': (1.5, 3.5),
    'max_len': 3,
}


def _inject_micro_bursts(values: np.ndarray, burst_prob: float = 0.03,
                         magnitude_range: Tuple[float, float] = (1.5, 3.0),
                         max_len: int = 3) -> np.ndarray:
    """Inject micro-bursts (spikes) into a time series."""
    data = np.asarray(values, dtype=float).copy()
    if len(data) == 0:
        return data
    burst_flags = np.random.random(len(data)) < burst_prob
    burst_indices = np.where(burst_flags)[0]
    if len(burst_indices) == 0:
        return data
    for idx in burst_indices:
        burst_len = np.random.randint(1, max_len + 1)
        burst_mag = np.random.uniform(*magnitude_range)
        end_idx = min(idx + burst_len, len(data))
        baseline = max(data[idx], 0.001)
        for j in range(idx, end_idx):
            decay = 1 - (j - idx) / burst_len
            data[j] = max(data[j], baseline * burst_mag * max(decay, 0.1))
    return data


def _apply_micro_bursts_df(df: pd.DataFrame, burst_config: Optional[Dict] = None) -> pd.DataFrame:
    """Apply micro-bursts to DataFrame columns."""
    cfg = DEFAULT_BURST_CONFIG.copy()
    if burst_config:
        cfg.update(burst_config)
    cols = [c for c in cfg['columns'] if c in df.columns]
    if not cols:
        return df
    for col in cols:
        df.loc[:, col] = _inject_micro_bursts(
            df[col].to_numpy(),
            burst_prob=cfg['burst_prob'],
            magnitude_range=cfg['magnitude_range'],
            max_len=cfg['max_len'],
        )
    cpu_cols = {'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct'}
    if cpu_cols.issubset(df.columns):
        cu = df['cpu_user_pct'].to_numpy(dtype=float).clip(0, 100)
        cs = df['cpu_system_pct'].to_numpy(dtype=float).clip(0, 100)
        ci = df['cpu_iowait_pct'].to_numpy(dtype=float).clip(0, 100)
        total = cu + cs + ci
        over = total > 100
        if over.any():
            s = 100.0 / total[over]
            cu[over] *= s
            cs[over] *= s
            ci[over] *= s
        df.loc[:, 'cpu_user_pct'] = cu
        df.loc[:, 'cpu_system_pct'] = cs
        df.loc[:, 'cpu_iowait_pct'] = ci
        df.loc[:, 'cpu_idle_pct'] = np.clip(100.0 - cu - cs - ci, 0, 100)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# DAILY SCHEDULE COMPOSER
# ══════════════════════════════════════════════════════════════════════════════

def _compose_daily_schedule(
        n_rows: int,
        profile: str = 'developer',
        randomize: bool = True,
        apply_micro_bursts: bool = False,
        burst_config: Optional[Dict] = None,
) -> pd.DataFrame:
    """Compose a realistic daily schedule of user activities."""
    prof = USER_PROFILES.get(profile, USER_PROFILES['developer'])
    idle_day_ratio = prof['idle_day_ratio']
    sessions_per_day = prof['sessions_per_day']
    session_length_range = prof['session_length_range']
    morning_idle_range = prof.get('morning_idle_range', (30, 120))
    evening_idle_range = prof.get('evening_idle_range', (30, 90))
    logout_prob = prof.get('logout_probability', 0.60)
    inter_idle_range = prof.get('inter_session_idle_range', (10, 60))
    activity_weights = prof['activity_weights']

    work_activities = []
    for act_name, weight in activity_weights.items():
        if act_name in ACTIVITY_GENERATORS and act_name != 'IDLE_BACKGROUND':
            duration_ranges = {
                'BROWSING_CODING': (30, 120),
                'FILE_OPERATIONS': (4, 15),
                'PACKAGE_UPDATE': (6, 18),
                'BACKUP_RSYNC': (10, 35),
                'HEAVY_COMPUTE': (20, 120),
                'LARGE_DOWNLOAD': (5, 25),
            }
            dur_range = duration_ranges.get(act_name, (5, 30))
            work_activities.append((act_name, ACTIVITY_GENERATORS[act_name], dur_range, weight))

    if 'IDLE_BACKGROUND' in activity_weights and 'IDLE_BACKGROUND' in ACTIVITY_GENERATORS:
        work_activities.append(
            ('IDLE_BACKGROUND', ACTIVITY_GENERATORS['IDLE_BACKGROUND'],
             (5, 20), activity_weights['IDLE_BACKGROUND']))

    if len(work_activities) == 0:
        work_activities = [
            ('BROWSING_CODING', gen_browsing_coding, (30, 120), 70),
            ('IDLE_BACKGROUND', gen_idle_background, (5, 20), 25),
        ]

    chunks = []
    remaining = n_rows

    def _append_chunk(generator_func: Callable, duration: int) -> bool:
        nonlocal remaining
        n = min(duration, remaining)
        if n <= 0:
            return False
        chunk_df = generator_func(n).reset_index(drop=True)
        if apply_micro_bursts:
            chunk_df = _apply_micro_bursts_df(chunk_df, burst_config=burst_config)
        chunks.append(chunk_df)
        remaining -= len(chunk_df)
        return remaining > 0

    def _select_weighted_activity() -> Tuple[str, Callable, Tuple[int, int], float]:
        names, funcs, durations, weights = zip(*work_activities)
        weights_a = np.array(weights, dtype=float)
        probs = weights_a / weights_a.sum()
        idx = np.random.choice(len(work_activities), p=probs)
        return work_activities[idx]

    def _random_work_session(target_duration: int):
        nonlocal remaining
        session_remaining = min(target_duration, remaining)
        while session_remaining > 5 and remaining > 0:
            name, func, (min_dur, max_dur), _ = _select_weighted_activity()
            effective_min = min(min_dur, session_remaining)
            effective_max = min(max_dur, session_remaining)
            duration = (effective_min if effective_min >= effective_max else
                       np.random.randint(effective_min, effective_max + 1))
            duration = min(duration, session_remaining, remaining)
            if duration > 0:
                _append_chunk(func, duration)
                session_remaining -= duration

    while remaining > 0:
        if np.random.random() < idle_day_ratio:
            stale_duration = np.random.randint(720, 1440)
            if not _append_chunk(gen_idle_background, stale_duration):
                break
            continue

        morning_n = np.random.randint(morning_idle_range[0], morning_idle_range[1] + 1)
        if not _append_chunk(gen_idle_background, morning_n):
            break

        num_sessions = (np.random.randint(sessions_per_day[0], sessions_per_day[1] + 1)
                       if randomize else sessions_per_day[0])
        for session in range(num_sessions):
            if remaining <= 0:
                break

            login_n = np.random.randint(3, 8)
            if not _append_chunk(gen_user_login, login_n):
                break

            session_len = np.random.randint(session_length_range[0], session_length_range[1] + 1)
            _random_work_session(session_len)

            if remaining <= 0:
                break

            if np.random.random() < logout_prob:
                logout_n = np.random.randint(2, 6)
                if not _append_chunk(gen_logout_cooldown, logout_n):
                    break

            if session < num_sessions - 1 and np.random.random() < 0.7:
                break_n = np.random.randint(inter_idle_range[0], inter_idle_range[1] + 1)
                if not _append_chunk(gen_idle_background, break_n):
                    break

        if remaining > 0:
            evening_n = np.random.randint(evening_idle_range[0], evening_idle_range[1] + 1)
            if not _append_chunk(gen_idle_background, evening_n):
                break

    if len(chunks) == 0:
        return gen_idle_background(n_rows).iloc[:n_rows].reset_index(drop=True)

    result = pd.concat(chunks, ignore_index=True).iloc[:n_rows].reset_index(drop=True)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# SEEDING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def seed_data_update_user_activities(
        df: pd.DataFrame,
        timestamp_col: str = 'timestamp',
        randomize: bool = True,
        seed: int = 42,
        fixed_profile: Optional[str] = None,
        profile_day_span: Tuple[int, int] = (1, 3),
        apply_micro_bursts: bool = True,
        burst_config: Optional[Dict] = None,
        seed_all: bool = False,
) -> pd.DataFrame:
    """
    Inject synthetic user activities into DataFrame (either stale rows or all rows).
    
    Parameters
    ----------
    df : DataFrame with metrics (cpu_*, mem_*, disk_*, net_*, etc.)
    timestamp_col : Name of timestamp column
    randomize : Whether to randomize activity durations
    seed : Random seed for reproducibility
    fixed_profile : Force a single user profile (None = random)
    profile_day_span : Day range per profile block (min, max)
    apply_micro_bursts : Whether to add micro-burst spikes
    burst_config : Custom micro-burst configuration
    seed_all : If True, seed ALL rows; if False, only seed stale (repeated) rows
    
    Returns
    -------
    DataFrame with synthetic activities injected and phase labels added
    """
    # print constant totals 
    print(f"Total Memory: {MEM_TOTAL} bytes, Total Swap: {SWAP_TOTAL} bytes")
    print(f"Total Disk: {DISK_TOTAL} bytes, Total Disk Used Base: {DISK_TOTAL_USED_BASE} bytes")
    
    out = df.copy()
    ts = pd.to_datetime(out[timestamp_col])
    out[timestamp_col] = ts

    metric_cols = [
        'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
        'mem_available_bytes', 'mem_total_bytes',
        'swap_free_bytes', 'swap_total_bytes',
        'disk_used_pct', 'disk_used_bytes',
        'disk_read_rate', 'disk_write_rate',
        'net_in_bytes', 'net_out_bytes',
    ]
    available_metrics = [c for c in metric_cols if c in out.columns]

    if seed_all:
        stale_indices = out.index
        fresh_indices = pd.Index([])
        n_stale = len(out)
        n_fresh = 0
    else:
        same_as_prev = out[available_metrics].eq(out[available_metrics].shift(1))
        is_stale = same_as_prev.all(axis=1)
        is_stale.iloc[0] = False
        stale_indices = out.index[is_stale]
        fresh_indices = out.index[~is_stale]
        n_stale = len(stale_indices)
        n_fresh = len(fresh_indices)

    if n_stale > 0:
        np.random.seed(seed)
        rows_per_day = (int(round(86400 / max(ts.diff().dt.total_seconds().dropna().median(), 1)))
                       if len(ts) > 1 else 1440)
        rows_remaining = n_stale
        synthetic_chunks = []

        if fixed_profile and fixed_profile not in USER_PROFILES:
            raise ValueError(f"Unknown profile '{fixed_profile}'. Available: {list(USER_PROFILES)}")

        profile_names = list(USER_PROFILES.keys())
        min_days, max_days = profile_day_span
        if min_days > max_days:
            min_days, max_days = max_days, min_days

        current_profile = fixed_profile or np.random.choice(profile_names)
        block_rows_left = (rows_remaining if fixed_profile else
                          int(max(rows_per_day * np.random.randint(min_days, max_days + 1), 1)))

        while rows_remaining > 0:
            if not fixed_profile and block_rows_left <= 0:
                current_profile = np.random.choice(profile_names)
                block_rows_left = int(max(rows_per_day * np.random.randint(min_days, max_days + 1), 1))

            rows_this = rows_remaining if fixed_profile else min(rows_remaining, block_rows_left)
            chunk = _compose_daily_schedule(
                rows_this,
                profile=current_profile,
                randomize=randomize,
                apply_micro_bursts=apply_micro_bursts,
                burst_config=burst_config,
            )
            synthetic_chunks.append(chunk)
            rows_remaining -= len(chunk)
            block_rows_left -= len(chunk)

        synthetic = pd.concat(synthetic_chunks, ignore_index=True).iloc[:n_stale]
        stale_indices_sorted = stale_indices.sort_values()
        overwrite_cols = [c for c in synthetic.columns if c in out.columns and c != 'phase']
        for col in overwrite_cols:
            out.loc[stale_indices_sorted, col] = synthetic[col].values
        out.loc[stale_indices_sorted, 'phase'] = synthetic['phase'].values

    for idx in fresh_indices:
        out.at[idx, 'phase'] = 'ZABBIX_CAPTURED'

    cu = out['cpu_user_pct'].to_numpy(dtype=float).clip(0, 100)
    cs = out['cpu_system_pct'].to_numpy(dtype=float).clip(0, 100)
    ci = out['cpu_iowait_pct'].to_numpy(dtype=float).clip(0, 100)
    total_cpu = cu + cs + ci
    over = total_cpu > 100
    if over.any():
        s = 100.0 / total_cpu[over]
        cu[over] *= s
        cs[over] *= s
        ci[over] *= s

    out['cpu_user_pct'] = cu
    out['cpu_system_pct'] = cs
    out['cpu_iowait_pct'] = ci
    out['cpu_idle_pct'] = np.clip(100.0 - cu - cs - ci, 0, 100)
    out['cpu_total_pct'] = cu + cs + ci
    out['mem_used_bytes'] = out['mem_total_bytes'] - out['mem_available_bytes']
    out['mem_used_pct'] = (out['mem_used_bytes'] / out['mem_total_bytes']) * 100
    out['swap_used_bytes'] = out['swap_total_bytes'] - out['swap_free_bytes']
    out['swap_used_pct'] = np.where(out['swap_total_bytes'] > 0,
                                     (out['swap_used_bytes'] / out['swap_total_bytes']) * 100, 0)

    phase_map = {
        'IDLE_BACKGROUND': 0, 'USER_LOGIN': 1, 'BROWSING_CODING': 2,
        'PACKAGE_UPDATE': 3, 'FILE_OPERATIONS': 4, 'LOGOUT_COOLDOWN': 5,
        'BACKUP_RSYNC': 6, 'ZABBIX_CAPTURED': 7,
        'HEAVY_COMPUTE': 8, 'LARGE_DOWNLOAD': 9,
    }
    out['phase_code'] = out['phase'].map(phase_map).fillna(2).astype(int)
    out['is_anomaly'] = 0

    return out


# ══════════════════════════════════════════════════════════════════════════════
# BASE DATAFRAME CREATION
# ══════════════════════════════════════════════════════════════════════════════

def create_base_dataframe(
        num_days: int = 139,
        start: str = "2024-01-01 00:00:00",
        freq_seconds: int = 60,
        timestamp_col: str = 'timestamp',
        show_summary: bool = True,
) -> pd.DataFrame:
    """
    Create empty base DataFrame with proper schema and timestamp range.
    
    Parameters
    ----------
    num_days : Number of days of data
    start : Start datetime string
    freq_seconds : Sampling frequency in seconds
    timestamp_col : Name of timestamp column
    show_summary : Print summary information
    
    Returns
    -------
    DataFrame with all metric columns initialized to idle/zero values
    """
    total_rows = num_days * 24 * 60 * 60 // freq_seconds
    timestamps = pd.date_range(start=start, periods=total_rows, freq=f"{freq_seconds}s")

    df = pd.DataFrame({
        timestamp_col: timestamps,
        'cpu_user_pct': np.float64(0),
        'cpu_system_pct': np.float64(0),
        'cpu_iowait_pct': np.float64(0),
        'cpu_idle_pct': np.float64(100),
        'mem_available_bytes': np.float64(MEM_TOTAL),
        'mem_total_bytes': np.float64(MEM_TOTAL),
        'swap_free_bytes': np.float64(SWAP_TOTAL),
        'swap_total_bytes': np.float64(SWAP_TOTAL),
        'disk_used_pct': np.float64(0),
        'disk_used_bytes': np.float64(0),
        'disk_read_rate': np.float64(0),
        'disk_write_rate': np.float64(0),
        'net_in_bytes': np.float64(0),
        'net_out_bytes': np.float64(0),
    })

    df['cpu_total_pct'] = np.float64(0)
    df['mem_used_bytes'] = np.float64(0)
    df['mem_used_pct'] = np.float64(0)
    df['swap_used_bytes'] = np.float64(0)
    df['swap_used_pct'] = np.float64(0)

    if show_summary:
        end_ts = timestamps[-1]
        span_days = (end_ts - timestamps[0]).total_seconds() / 86400
        print("=" * 65)
        print("  Empty Base DataFrame — Ready for Synthetic Seeding")
        print("=" * 65)
        print(f"\n  Rows          : {total_rows:,}")
        print(f"  Time range    : {timestamps[0]}  →  {end_ts}")
        print(f"  Span          : {span_days:.1f} days  ({freq_seconds}s intervals)")
        print(f"  Columns       : {len(df.columns)}")
        print(f"  System specs  : MEM_TOTAL={MEM_TOTAL/1e9:.2f} GB, SWAP_TOTAL={SWAP_TOTAL/1e9:.2f} GB")
        nan_cols = df.columns[df.isna().any()].tolist()
        if nan_cols:
            print(f"\n  ⚠️  Columns with NaN: {', '.join(nan_cols)}")
        else:
            print(f"\n  ✅ No NaN values — all metrics initialised to idle/zero")
        print("=" * 65)

    return df
 
 
def validate_synthetic_vs_real(df_real, df_synth, metrics=None, warn_thresh=50, bad_thresh=200):
    """Compare synthetic dataset against real fresh-row statistics.
    
    Args:
        df_real: Real Zabbix DataFrame (e.g. zabbix_df_10k)
        df_synth: Seeded synthetic DataFrame (e.g. df_seeded)
        metrics: List of metric columns to compare (default: all 11 model features)
        warn_thresh: % difference threshold for WARN (default 50)
        bad_thresh: % difference threshold for BAD (default 200)
    
    Returns:
        DataFrame with comparison results per metric
    """
    if metrics is None:
        metrics = ['cpu_user_pct','cpu_system_pct','cpu_iowait_pct','cpu_idle_pct',
                   'mem_available_bytes','swap_free_bytes','disk_used_pct',
                   'disk_read_rate','disk_write_rate','net_in_bytes','net_out_bytes']

    # Detect fresh (non-stale) rows in real data
    same = df_real[metrics].eq(df_real[metrics].shift(1))
    stale = same.all(axis=1)
    stale.iloc[0] = False
    fresh = df_real[~stale]
    
    results = []
    for m in metrics:
        fm, sm = fresh[m].mean(), df_synth[m].mean()
        diff_pct = abs(sm - fm) / (abs(fm) + 1e-9) * 100
        status = 'OK' if diff_pct < warn_thresh else 'WARN' if diff_pct < bad_thresh else 'BAD'
        results.append({
            'metric': m,
            'real_mean': round(fm, 1),
            'synth_mean': round(sm, 1),
            'diff_pct': round(diff_pct, 0),
            'status': status,
            'real_range': f"[{fresh[m].min():.0f}, {fresh[m].max():.0f}]",
            'synth_range': f"[{df_synth[m].min():.0f}, {df_synth[m].max():.0f}]",
        })
    
    result_df = pd.DataFrame(results)
    
    # Print summary
    for _, r in result_df.iterrows():
        print(f"{r['metric']:25s} real={r['real_mean']:>10.1f}  synth={r['synth_mean']:>10.1f}  diff={r['diff_pct']:>4.0f}%  {r['status']}  |  {r['real_range']} vs {r['synth_range']}")
    
    if 'cpu_total_pct' in df_synth.columns:
        print(f"\nCPU max total = {df_synth['cpu_total_pct'].max():.1f}  (must be <= 100.0)")
    if 'phase' in df_synth.columns:
        print(f"Phase distribution: {dict(df_synth['phase'].value_counts().sort_index())}")
    
    n_bad = (result_df['status'] == 'BAD').sum()
    n_warn = (result_df['status'] == 'WARN').sum()
    print(f"\nSummary: {len(metrics)} metrics — {len(metrics)-n_bad-n_warn} OK, {n_warn} WARN, {n_bad} BAD")
    
    return result_df


print("✅ Synthetic Dataset Seed Module loaded successfully!")
