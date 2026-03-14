import os
from turtle import pd

# Global constants
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data')


# ── Default Zabbix column mapping ────────────────────────────────────
ZABBIX_COLUMN_MAP = {
    'ts': 'timestamp',
    'system.cpu.util[,user]': 'cpu_user_pct',
    'system.cpu.util[,system]': 'cpu_system_pct',
    'system.cpu.util[,iowait]': 'cpu_iowait_pct',
    'system.cpu.util[,idle]': 'cpu_idle_pct',
    'vm.memory.size[available]': 'mem_available_bytes',
    'vm.memory.size[total]': 'mem_total_bytes',
    'system.swap.size[,free]': 'swap_free_bytes',
    'system.swap.size[,total]': 'swap_total_bytes',
    'vfs.fs.size[/,pused]': 'disk_used_pct',
    'vfs.fs.size[/,used]': 'disk_used_bytes',
    'vfs.dev.read.rate[sda]': 'disk_read_rate',
    'vfs.dev.write.rate[sda]': 'disk_write_rate',
    'net.if.in["ens33"]': 'net_in_bytes',
    'net.if.out["ens33"]': 'net_out_bytes',
}


def load_zabbix_csv(
    csv_path,
    column_map=None,
    timestamp_col='timestamp',
    derive_features=True,
    show_summary=True,
):
    """
    Load a Zabbix CSV export, rename columns to friendly names,
    parse timestamps, and optionally derive useful features.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file exported from Zabbix.
    column_map : dict or None
        Mapping from raw Zabbix column names to friendly names.
        If None, uses ZABBIX_COLUMN_MAP (60s Ubuntu-quannh layout).
    timestamp_col : str, default='timestamp'
        Name of the timestamp column after renaming.
    derive_features : bool, default=True
        If True, compute cpu_total_pct, mem_used_bytes/pct,
        swap_used_bytes/pct from the base columns.
    show_summary : bool, default=True
        If True, print a dataset overview and statistics.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with friendly column names, sorted by
        timestamp, with derived features appended.

    Examples
    --------
    >>> df = load_zabbix_csv(r"data/zabbix_Ubuntu-quannh_train_60s_7d.csv")
    >>> df = load_zabbix_csv("other_host.csv", column_map={...}, show_summary=False)
    """
    import pandas as pd
    import numpy as np
    from IPython.display import display
    if column_map is None:
        column_map = ZABBIX_COLUMN_MAP

    # ── Read & rename ─────────────────────────────────────────────────
    raw_df = pd.read_csv(csv_path)
    df = raw_df.rename(columns=column_map)

    # ── Parse timestamp & sort ────────────────────────────────────────
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values(timestamp_col).reset_index(drop=True)

    # ── Derive features ───────────────────────────────────────────────
    if derive_features:
        df['cpu_total_pct'] = (
            df['cpu_user_pct'] + df['cpu_system_pct'] + df['cpu_iowait_pct']
        )
        df['mem_used_bytes'] = df['mem_total_bytes'] - df['mem_available_bytes']
        df['mem_used_pct'] = (df['mem_used_bytes'] / df['mem_total_bytes']) * 100
        df['swap_used_bytes'] = df['swap_total_bytes'] - df['swap_free_bytes']
        df['swap_used_pct'] = np.where(
            df['swap_total_bytes'] > 0,
            (df['swap_used_bytes'] / df['swap_total_bytes']) * 100,
            0,
        )

    # ── Summary ───────────────────────────────────────────────────────
    if show_summary:
        print("=" * 65)
        print("   Collected monitored data Zabbix (60s x 7 days)")
        print("=" * 65)
        print(f"\nShape: {df.shape[0]:,} rows  x  {df.shape[1]} columns")
        print(f"Time range: {df[timestamp_col].min()}  →  {df[timestamp_col].max()}")
        print(f"Sampling freq: ~60 seconds")
        print(f"Total Memory: {df['mem_total_bytes'].iloc[0] / (1024**3):.2f} GB")
        print(f"Total Swap: {df['swap_total_bytes'].iloc[0] / (1024**3):.2f} GB")

        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        print("\nMissing Values:")
        for col in missing[missing > 0].index:
            print(f"   {col:25s}  →  {missing[col]:5d}  ({missing_pct[col]:.1f}%)")
        if missing.sum() == 0:
            print("   ✅ No missing values!")

        print("\nFeature Statistics:")
        feature_cols = [c for c in df.columns if c != timestamp_col]
        display(df[feature_cols].describe().round(2))
        print("\nRows with swap usage > 0:")
        display(df.loc[df.get('swap_used_bytes', pd.Series(dtype=float)) > 0].head(5))

    return df

def create_df_empty_value(num_sample = 200000, timestamp = None, derive_features = True):
    """
    Create a DataFrame with the same structure as the Zabbix dataset
    but filled with NaN values, for testing purposes.

    Returns
    -------
    pd.DataFrame
        An empty DataFrame with the same columns as the Zabbix dataset.
    """
    import pandas as pd
    import numpy as np
    columns = list(ZABBIX_COLUMN_MAP.values()) + [
        'cpu_total_pct', 'mem_used_bytes', 'mem_used_pct',
        'swap_used_bytes', 'swap_used_pct'
    ]
    df_empty = pd.DataFrame(columns=columns, index=range(num_sample))
    if timestamp is not None:
        df_empty['timestamp'] = pd.date_range(start=timestamp, periods=num_sample, freq='60s')
    # plot the base total value on features
    df_empty['cpu_user_pct'] = 0
    df_empty['cpu_system_pct'] = 5
    df_empty['cpu_iowait_pct'] = 95
    df_empty['mem_total_bytes'] = 8 * 1024**3  # 8 GB
    df_empty['mem_available_bytes'] = 8 * 1024**3  # 8 GB
    df_empty['swap_total_bytes'] = 2 * 1024**3  # 2 GB
    df_empty['swap_free_bytes'] = 2 * 1024**3  # 2 GB
    if derive_features:
        df_empty['cpu_total_pct'] = (
            df_empty['cpu_user_pct'] + df_empty['cpu_system_pct'] + df_empty['cpu_iowait_pct']
        )
        df_empty['mem_used_bytes'] = df_empty['mem_total_bytes'] - df_empty['mem_available_bytes']
        df_empty['mem_used_pct'] = (df_empty['mem_used_bytes'] / df_empty['mem_total_bytes']) * 100
        df_empty['swap_used_bytes'] = df_empty['swap_total_bytes'] - df_empty['swap_free_bytes']
        df_empty['swap_used_pct'] = np.where(
            df_empty['swap_total_bytes'] > 0,
            (df_empty['swap_used_bytes'] / df_empty['swap_total_bytes']) * 100,
            0,
)
    return df_empty
 
print("✅ Commons loaded successfully!")
