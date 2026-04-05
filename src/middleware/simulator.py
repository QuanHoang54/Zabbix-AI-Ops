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
    data['system.swap.size[,free]'] = np.full(n_rows, 2 * 1024**3)
    data['system.swap.size[,total]'] = np.full(n_rows, 2 * 1024**3)

    return pd.DataFrame(data)
