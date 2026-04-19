"""
Simulation scenarios for demo/testing without a live Zabbix server.
"""

from datetime import datetime, timedelta
from typing import Tuple

import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════
# Anomaly Simulation Scenarios
# ══════════════════════════════════════════════════════════════════
SCENARIOS = {
    'normal': {
        'system.cpu.util[,user]': (1, 15),
        'system.cpu.util[,system]': (1, 5),
        'system.cpu.util[,iowait]': (0, 1),
        'system.cpu.util[,idle]': (80, 97),
        'vm.memory.size[available]': (1.5e9, 2.5e9),
        'vfs.fs.size[/,pused]': (70, 76),
        'vfs.fs.size[/,used]': (13e9, 15e9),
        'vfs.dev.read.rate[sda]': (0, 50),
        'vfs.dev.write.rate[sda]': (0, 30),
        'net.if.in["ens33"]': (500, 5000),
        'net.if.out["ens33"]': (200, 2000),
    },
    'cpu_spike': {
        'system.cpu.util[,user]': (85, 99),
        'system.cpu.util[,system]': (0.5, 1.5),
        'system.cpu.util[,iowait]': (0, 0.5),
        'system.cpu.util[,idle]': (0, 5),
        'vm.memory.size[available]': (0.5e9, 1e9),
        'vfs.fs.size[/,pused]': (70, 76),
        'vfs.fs.size[/,used]': (13e9, 15e9),
        'vfs.dev.read.rate[sda]': (0, 10),
        'vfs.dev.write.rate[sda]': (0, 5),
        'net.if.in["ens33"]': (500, 3000),
        'net.if.out["ens33"]': (200, 1000),
    },
    'net_flood': {
        'system.cpu.util[,user]': (50, 80),
        'system.cpu.util[,system]': (10, 30),
        'system.cpu.util[,iowait]': (0, 2),
        'system.cpu.util[,idle]': (0, 15),
        'vm.memory.size[available]': (0.8e9, 1.5e9),
        'vfs.fs.size[/,pused]': (70, 76),
        'vfs.fs.size[/,used]': (13e9, 15e9),
        'vfs.dev.read.rate[sda]': (0, 30),
        'vfs.dev.write.rate[sda]': (0, 20),
        'net.if.in["ens33"]': (500_000, 2_000_000),
        'net.if.out["ens33"]': (200_000, 800_000),
    },
    'disk_storm': {
        'system.cpu.util[,user]': (40, 70),
        'system.cpu.util[,system]': (15, 35),
        'system.cpu.util[,iowait]': (10, 40),
        'system.cpu.util[,idle]': (0, 10),
        'vm.memory.size[available]': (0.5e9, 1.2e9),
        'vfs.fs.size[/,pused]': (75, 90),
        'vfs.fs.size[/,used]': (14e9, 17e9),
        'vfs.dev.read.rate[sda]': (500, 3000),
        'vfs.dev.write.rate[sda]': (500, 3000),
        'net.if.in["ens33"]': (1000, 8000),
        'net.if.out["ens33"]': (5000, 50000),
    },

    # ── Transitional scenarios for gradual escalation demos ───────
    'mild_stress': {
        'system.cpu.util[,user]': (20, 40),
        'system.cpu.util[,system]': (3, 8),
        'system.cpu.util[,iowait]': (0, 3),
        'system.cpu.util[,idle]': (55, 75),
        'vm.memory.size[available]': (1.2e9, 1.8e9),
        'vfs.fs.size[/,pused]': (72, 78),
        'vfs.fs.size[/,used]': (13.5e9, 15.5e9),
        'vfs.dev.read.rate[sda]': (10, 100),
        'vfs.dev.write.rate[sda]': (5, 60),
        'net.if.in["ens33"]': (1000, 10000),
        'net.if.out["ens33"]': (500, 5000),
    },
    'moderate_stress': {
        'system.cpu.util[,user]': (40, 65),
        'system.cpu.util[,system]': (8, 20),
        'system.cpu.util[,iowait]': (2, 8),
        'system.cpu.util[,idle]': (20, 40),
        'vm.memory.size[available]': (0.8e9, 1.3e9),
        'vfs.fs.size[/,pused]': (75, 82),
        'vfs.fs.size[/,used]': (14e9, 16e9),
        'vfs.dev.read.rate[sda]': (50, 300),
        'vfs.dev.write.rate[sda]': (30, 200),
        'net.if.in["ens33"]': (5000, 50000),
        'net.if.out["ens33"]': (2000, 20000),
    },
    'high_stress': {
        'system.cpu.util[,user]': (65, 85),
        'system.cpu.util[,system]': (10, 25),
        'system.cpu.util[,iowait]': (5, 15),
        'system.cpu.util[,idle]': (5, 15),
        'vm.memory.size[available]': (0.5e9, 0.9e9),
        'vfs.fs.size[/,pused]': (78, 88),
        'vfs.fs.size[/,used]': (14.5e9, 17e9),
        'vfs.dev.read.rate[sda]': (200, 1000),
        'vfs.dev.write.rate[sda]': (200, 800),
        'net.if.in["ens33"]': (10000, 200000),
        'net.if.out["ens33"]': (5000, 100000),
    },
    'disaster_mixed': {
        'system.cpu.util[,user]': (88, 99),
        'system.cpu.util[,system]': (15, 35),
        'system.cpu.util[,iowait]': (10, 30),
        'system.cpu.util[,idle]': (0, 3),
        'vm.memory.size[available]': (0.2e9, 0.5e9),
        'vfs.fs.size[/,pused]': (85, 95),
        'vfs.fs.size[/,used]': (16e9, 18e9),
        'vfs.dev.read.rate[sda]': (500, 3000),
        'vfs.dev.write.rate[sda]': (500, 2500),
        'net.if.in["ens33"]': (200000, 1_000_000),
        'net.if.out["ens33"]': (100000, 500_000),
    },

    # ══════════════════════════════════════════════════════════════
    # Attack-type scenarios — match attack_dataset_seed signatures
    # ══════════════════════════════════════════════════════════════

    # DDoS flood: massive inbound network, high CPU system, disk stays FLAT
    'ddos_flood': {
        'system.cpu.util[,user]': (20, 30),
        'system.cpu.util[,system]': (30, 45),
        'system.cpu.util[,iowait]': (0, 0.5),       # KEY: near zero iowait
        'system.cpu.util[,idle]': (0, 10),
        'vm.memory.size[available]': (0.6e9, 1.0e9),
        'vfs.fs.size[/,pused]': (72, 73),            # KEY: disk stays FLAT
        'vfs.fs.size[/,used]': (13.5e9, 13.8e9),     # KEY: barely changes
        'vfs.dev.read.rate[sda]': (1, 10),            # KEY: low disk I/O
        'vfs.dev.write.rate[sda]': (5, 20),           # only journal/logging
        'net.if.in["ens33"]': (2_000_000, 10_000_000), # massive inbound flood
        'net.if.out["ens33"]': (50_000, 150_000),
    },

    # Data exfiltration: massive outbound network, high disk reads
    'data_exfiltration': {
        'system.cpu.util[,user]': (18, 28),
        'system.cpu.util[,system]': (8, 15),
        'system.cpu.util[,iowait]': (3, 10),
        'system.cpu.util[,idle]': (30, 50),
        'vm.memory.size[available]': (0.8e9, 1.3e9),
        'vfs.fs.size[/,pused]': (73, 79),
        'vfs.fs.size[/,used]': (13.5e9, 15e9),
        'vfs.dev.read.rate[sda]': (200, 500),
        'vfs.dev.write.rate[sda]': (5, 20),
        'net.if.in["ens33"]': (2000, 8000),
        'net.if.out["ens33"]': (250_000, 400_000),
    },

    # Ransomware: extreme disk I/O (encrypt), very high CPU user, high iowait
    'ransomware': {
        'system.cpu.util[,user]': (45, 60),
        'system.cpu.util[,system]': (10, 20),
        'system.cpu.util[,iowait]': (20, 35),
        'system.cpu.util[,idle]': (0, 5),
        'vm.memory.size[available]': (0.4e9, 0.8e9),
        'vfs.fs.size[/,pused]': (78, 88),
        'vfs.fs.size[/,used]': (15e9, 17e9),
        'vfs.dev.read.rate[sda]': (800, 2000),
        'vfs.dev.write.rate[sda]': (800, 2500),
        'net.if.in["ens33"]': (500, 3000),
        'net.if.out["ens33"]': (200, 1500),
    },

    # Memory leak: memory near-exhaustion, high swap, moderate CPU
    'memory_leak': {
        'system.cpu.util[,user]': (30, 50),
        'system.cpu.util[,system]': (10, 20),
        'system.cpu.util[,iowait]': (5, 15),
        'system.cpu.util[,idle]': (15, 35),
        'vm.memory.size[available]': (0.15e9, 0.4e9),
        'vfs.fs.size[/,pused]': (74, 80),
        'vfs.fs.size[/,used]': (14e9, 15.5e9),
        'vfs.dev.read.rate[sda]': (20, 100),
        'vfs.dev.write.rate[sda]': (30, 120),
        'net.if.in["ens33"]': (1000, 5000),
        'net.if.out["ens33"]': (500, 3000),
    },

    # Fork bomb: CPU user+system both maxed, memory exhaustion
    'fork_bomb': {
        'system.cpu.util[,user]': (45, 50),
        'system.cpu.util[,system]': (45, 50),
        'system.cpu.util[,iowait]': (0, 2),
        'system.cpu.util[,idle]': (0, 2),
        'vm.memory.size[available]': (0.1e9, 0.3e9),
        'vfs.fs.size[/,pused]': (75, 82),
        'vfs.fs.size[/,used]': (14e9, 16e9),
        'vfs.dev.read.rate[sda]': (50, 200),
        'vfs.dev.write.rate[sda]': (50, 200),
        'net.if.in["ens33"]': (500, 3000),
        'net.if.out["ens33"]': (200, 1500),
    },

    # Disk failure: extreme iowait, erratic disk I/O
    'disk_failure': {
        'system.cpu.util[,user]': (5, 15),
        'system.cpu.util[,system]': (10, 25),
        'system.cpu.util[,iowait]': (45, 65),
        'system.cpu.util[,idle]': (0, 10),
        'vm.memory.size[available]': (0.6e9, 1.0e9),
        'vfs.fs.size[/,pused]': (80, 92),
        'vfs.fs.size[/,used]': (15e9, 17.5e9),
        'vfs.dev.read.rate[sda]': (0, 3000),
        'vfs.dev.write.rate[sda]': (0, 2000),
        'net.if.in["ens33"]': (500, 3000),
        'net.if.out["ens33"]': (200, 1500),
    },

    # Heavy transfer: apt upgrade / git clone / dataset download
    # KEY difference from DDoS: disk GROWS, high iowait, net_in → disk_write correlated
    'heavy_transfer': {
        'system.cpu.util[,user]': (15, 30),
        'system.cpu.util[,system]': (25, 50),
        'system.cpu.util[,iowait]': (10, 25),         # KEY: high iowait
        'system.cpu.util[,idle]': (0, 15),
        'vm.memory.size[available]': (1.0e9, 2.5e9),
        'vfs.fs.size[/,pused]': (50, 70),             # KEY: disk rapidly GROWING
        'vfs.fs.size[/,used]': (25e9, 42e9),          # large growth
        'vfs.dev.read.rate[sda]': (30, 150),           # extraction / processing
        'vfs.dev.write.rate[sda]': (40, 130),          # writing downloaded data
        'net.if.in["ens33"]': (5_000_000, 200_000_000), # large download
        'net.if.out["ens33"]': (20_000, 250_000),     # low outbound (just ACKs)
    },
}


# ══════════════════════════════════════════════════════════════════
# Demo Scenarios — phased timelines for realistic presentations
# ══════════════════════════════════════════════════════════════════
#
# Each demo defines an ordered list of phases.  The runner walks
# through them sequentially, spending `iterations` cycles in each.
#
# Run with:
#   python run_middleware.py --scenario 1          # gradual escalation
#   python run_middleware.py --scenario 2          # fast email trigger
# ──────────────────────────────────────────────────────────────────

DEMO_SCENARIOS = {
    1: {
        'name': 'Gradual Escalation',
        'description': (
            'Normal baseline → mild stress → moderate pressure → '
            'High severity → Disaster.  Mixed attack signatures '
            '(CPU + disk + network).  Total ~12 iterations.'
        ),
        'phases': [
            {'iterations': 3, 'scenario': 'normal',          'label': 'Normal baseline'},
            {'iterations': 2, 'scenario': 'mild_stress',     'label': 'Mild stress — early signs'},
            {'iterations': 2, 'scenario': 'moderate_stress',  'label': 'Moderate pressure building'},
            {'iterations': 2, 'scenario': 'high_stress',     'label': 'HIGH — investigation needed'},
            {'iterations': 3, 'scenario': 'disaster_mixed',  'label': 'DISASTER — full system overload'},
        ],
    },
    2: {
        'name': 'Email Alert Trigger',
        'description': (
            'Brief normal then rapid escalation to High/Disaster.  '
            'Designed to hit the consecutive-hit threshold and fire '
            'an email alert.  Total ~7 iterations.'
        ),
        'phases': [
            {'iterations': 1, 'scenario': 'normal',          'label': 'Brief normal'},
            {'iterations': 2, 'scenario': 'high_stress',     'label': 'High severity ramp-up'},
            {'iterations': 4, 'scenario': 'disaster_mixed',  'label': 'Sustained disaster — email fires'},
        ],
    },

    # ── Attack-specific demo scenarios ────────────────────────────
    3: {
        'name': 'DDoS Flood Attack',
        'description': (
            'Normal → Warning → DDoS flood.  Simulates massive inbound '
            'network traffic saturating the host.  Expect High/Disaster '
            'severity + XGBoost classification as ddos_flood.'
        ),
        'phases': [
            {'iterations': 2, 'scenario': 'normal',      'label': 'Normal baseline'},
            {'iterations': 2, 'scenario': 'mild_stress',  'label': 'Early network pressure'},
            {'iterations': 4, 'scenario': 'ddos_flood',   'label': 'DDoS FLOOD — massive inbound traffic'},
        ],
    },
    4: {
        'name': 'Ransomware Encryption',
        'description': (
            'Normal → disk activity ramp → Ransomware.  Simulates '
            'file encryption with extreme read/write I/O + high CPU. '
            'Expect Disaster severity + ransomware classification.'
        ),
        'phases': [
            {'iterations': 2, 'scenario': 'normal',       'label': 'Normal baseline'},
            {'iterations': 2, 'scenario': 'disk_storm',   'label': 'Disk activity increasing'},
            {'iterations': 4, 'scenario': 'ransomware',   'label': 'RANSOMWARE — encrypting files'},
        ],
    },
    5: {
        'name': 'Data Exfiltration',
        'description': (
            'Normal → mild → Data exfiltration.  Simulates attacker '
            'reading sensitive files and sending them out via network. '
            'Expect High severity + data_exfiltration classification.'
        ),
        'phases': [
            {'iterations': 2, 'scenario': 'normal',             'label': 'Normal baseline'},
            {'iterations': 2, 'scenario': 'mild_stress',         'label': 'Light reconnaissance activity'},
            {'iterations': 4, 'scenario': 'data_exfiltration',   'label': 'EXFILTRATION — data leaving host'},
        ],
    },
    6: {
        'name': 'Memory Leak',
        'description': (
            'Normal → moderate → Memory exhaustion.  Simulates a '
            'process slowly leaking memory until swap is heavily used. '
            'Expect High/Disaster severity + memory_leak classification.'
        ),
        'phases': [
            {'iterations': 2, 'scenario': 'normal',          'label': 'Normal baseline'},
            {'iterations': 2, 'scenario': 'moderate_stress',  'label': 'Memory usage climbing'},
            {'iterations': 4, 'scenario': 'memory_leak',      'label': 'MEMORY LEAK — near exhaustion'},
        ],
    },
    7: {
        'name': 'Fork Bomb',
        'description': (
            'Normal → Fork bomb.  Simulates rapid process spawning '
            'saturating CPU and memory simultaneously. '
            'Expect Disaster severity + fork_bomb classification.'
        ),
        'phases': [
            {'iterations': 2, 'scenario': 'normal',      'label': 'Normal baseline'},
            {'iterations': 2, 'scenario': 'high_stress',  'label': 'System under growing load'},
            {'iterations': 4, 'scenario': 'fork_bomb',    'label': 'FORK BOMB — total CPU saturation'},
        ],
    },
    8: {
        'name': 'Disk Failure',
        'description': (
            'Normal → I/O issues → Disk failure.  Simulates a disk '
            'controller failing with extreme iowait and erratic I/O. '
            'Expect High/Disaster severity + disk_failure classification.'
        ),
        'phases': [
            {'iterations': 2, 'scenario': 'normal',       'label': 'Normal baseline'},
            {'iterations': 2, 'scenario': 'moderate_stress', 'label': 'I/O latency increasing'},
            {'iterations': 4, 'scenario': 'disk_failure',  'label': 'DISK FAILURE — controller failing'},
        ],
    },
}


def get_demo_phase(demo_id: int, iteration: int) -> Tuple[str, str, bool]:
    """
    Return the (scenario_name, phase_label, is_last_iter) for a given
    demo scenario at the current iteration.

    If iteration exceeds all phases, repeats the last phase.
    """
    if demo_id not in DEMO_SCENARIOS:
        raise ValueError(
            f"Unknown demo scenario {demo_id}. "
            f"Available: {list(DEMO_SCENARIOS.keys())}"
        )

    demo = DEMO_SCENARIOS[demo_id]
    total = sum(p['iterations'] for p in demo['phases'])
    cumulative = 0
    for phase in demo['phases']:
        cumulative += phase['iterations']
        if iteration <= cumulative:
            return phase['scenario'], phase['label'], iteration >= total

    # Past all phases — repeat last
    last = demo['phases'][-1]
    return last['scenario'], last['label'], True


def get_demo_total_iterations(demo_id: int) -> int:
    """Return total number of iterations for a demo scenario."""
    return sum(p['iterations'] for p in DEMO_SCENARIOS[demo_id]['phases'])


def simulate_data(n_rows: int, scenario: str) -> pd.DataFrame:
    """
    Generate a simulated Zabbix metrics DataFrame for a given anomaly scenario.

    Parameters
    ----------
    n_rows : int
        Number of 60-second datapoints to generate (typically == window_size)
    scenario : str
        One of: 'normal', 'cpu_spike', 'net_flood', 'disk_storm'

    Returns
    -------
    pd.DataFrame with columns matching Zabbix raw item keys + 'ts'
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Available: {list(SCENARIOS.keys())}")

    now = datetime.now()
    timestamps = [now - timedelta(seconds=60 * (n_rows - i - 1)) for i in range(n_rows)]
    data = {'ts': timestamps}

    for key, rng in SCENARIOS[scenario].items():
        data[key] = np.random.uniform(rng[0], rng[1], n_rows)

    # Fixed system constants
    data['vm.memory.size[total]'] = np.full(n_rows, 8 * 1024**3)
    total_swap = 2 * 1024**3
    data['system.swap.size[,total]'] = np.full(n_rows, total_swap)

    # Swap usage varies by scenario
    if scenario in ('memory_leak', 'fork_bomb'):
        # Heavy swap usage: 50–80% of swap consumed
        swap_free_frac = np.random.uniform(0.20, 0.50, n_rows)
        data['system.swap.size[,free]'] = swap_free_frac * total_swap
    elif scenario in ('high_stress', 'disaster_mixed', 'ransomware', 'disk_failure'):
        # Moderate swap usage: 20–40% consumed
        swap_free_frac = np.random.uniform(0.60, 0.80, n_rows)
        data['system.swap.size[,free]'] = swap_free_frac * total_swap
    else:
        data['system.swap.size[,free]'] = np.full(n_rows, total_swap)

    return pd.DataFrame(data)
