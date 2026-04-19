"""CIC-IDS2017 data loader, cleaner, and label grouper."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / 'Users' / 'tonydinh' / 'src' / 'CIC_data'

# Map sub-labels (as appearing in Label column) -> grouped class
LABEL_GROUPS: Dict[str, str] = {
    'Benign': 'Benign',
    'DDoS': 'DDoS',
    'PortScan': 'PortScan',
    'Bot': 'Bot',
    'FTP-Patator': 'BruteForce',
    'SSH-Patator': 'BruteForce',
    # Web attacks use a special separator char in the source
    # (encoded as '�' in cp1252); match by 'Web Attack' prefix below.
}

GROUPED_CLASSES = ['Benign', 'DDoS', 'PortScan', 'Bot', 'BruteForce', 'WebAttack']


def _group_label(raw: str) -> str:
    if raw in LABEL_GROUPS:
        return LABEL_GROUPS[raw]
    if isinstance(raw, str) and raw.startswith('Web Attack'):
        return 'WebAttack'
    return raw  # unknown labels passed through (will be filtered later)


def load_raw(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load and concatenate all CIC parquet files."""
    files = sorted(glob.glob(str(data_dir / '*.parquet')))
    if not files:
        raise FileNotFoundError(f"No parquet files in {data_dir}")
    print(f"  Loading {len(files)} parquet files from {data_dir}")
    parts = []
    for f in files:
        df = pd.read_parquet(f)
        print(f"    {Path(f).name}: {df.shape}")
        parts.append(df)
    df_all = pd.concat(parts, axis=0, ignore_index=True)
    print(f"  Combined: {df_all.shape}")
    return df_all


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Replace inf with NaN, drop NaN rows, drop zero-variance columns."""
    label_col = df['Label'].astype(str)
    feat = df.drop(columns=['Label'])

    # Coerce all features to numeric; replace inf
    feat = feat.apply(pd.to_numeric, errors='coerce')
    feat = feat.replace([np.inf, -np.inf], np.nan)

    n_before = len(feat)
    mask = feat.notna().all(axis=1)
    feat = feat[mask]
    label_col = label_col[mask]
    print(f"  Dropped {n_before - len(feat):,} rows with NaN/Inf")

    # Drop zero-variance columns
    nunique = feat.nunique(dropna=False)
    zero_var = nunique[nunique <= 1].index.tolist()
    if zero_var:
        feat = feat.drop(columns=zero_var)
        print(f"  Dropped {len(zero_var)} zero-variance columns: {zero_var[:5]}{'...' if len(zero_var) > 5 else ''}")

    out = feat.copy()
    out['Label'] = label_col.values
    return out


def group_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Apply label grouping; drop rows whose group is not in GROUPED_CLASSES."""
    df = df.copy()
    df['Label'] = df['Label'].astype(str).apply(_group_label)
    keep = df['Label'].isin(GROUPED_CLASSES)
    n_drop = (~keep).sum()
    if n_drop:
        print(f"  Dropped {n_drop:,} rows with un-grouped labels: "
              f"{df.loc[~keep, 'Label'].unique().tolist()}")
    df = df[keep].reset_index(drop=True)
    return df


def undersample_benign(df: pd.DataFrame, ratio: float = 5.0, seed: int = 42) -> pd.DataFrame:
    """Reduce Benign rows to ratio × largest attack-class size."""
    counts = df['Label'].value_counts()
    largest_attack = counts.drop('Benign', errors='ignore').max()
    target = int(largest_attack * ratio)
    benign = df[df['Label'] == 'Benign']
    if len(benign) <= target:
        print(f"  Benign already <= target ({len(benign):,} <= {target:,}), no undersample")
        return df.reset_index(drop=True)
    benign_s = benign.sample(n=target, random_state=seed)
    other = df[df['Label'] != 'Benign']
    out = pd.concat([benign_s, other], axis=0).sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"  Undersampled Benign: {len(benign):,} -> {target:,} (ratio {ratio:g}× largest attack {largest_attack:,})")
    return out


def load_prepared(
    data_dir: Path = DATA_DIR,
    benign_ratio: float = 5.0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Full pipeline: load -> clean -> group -> undersample.

    Returns (X_df, y_series, feature_names).
    """
    df = load_raw(data_dir)
    df = clean(df)
    df = group_labels(df)
    df = undersample_benign(df, ratio=benign_ratio, seed=seed)

    print("\n  Final class distribution:")
    for label, cnt in df['Label'].value_counts().sort_values(ascending=False).items():
        pct = cnt / len(df) * 100
        print(f"    {label:>12s}: {cnt:>9,} ({pct:5.2f}%)")

    y = df['Label']
    X = df.drop(columns=['Label'])
    return X, y, X.columns.tolist()
