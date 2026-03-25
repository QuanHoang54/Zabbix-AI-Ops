"""
Simulation scenarios for demo/testing without a live Zabbix server.
"""

from datetime import datetime, timedelta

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
}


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
