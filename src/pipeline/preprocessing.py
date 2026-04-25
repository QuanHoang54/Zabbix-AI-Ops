"""
Zabbix Preprocessing Pipeline — reusable for training and inference.

Handles:
- Column mapping (Zabbix raw keys → friendly names)
- Feature derivation (mem_used_pct, swap_used_pct, etc.)
- Missing value handling (ffill/bfill, interpolate, mean, zero)
- StandardScaler fit/transform
- Sliding window sequence creation for LSTM input
- Temporal train/val/test splitting
- Save/load for production deployment
"""

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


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
    # ── 6 features added for DDoS / brute_force detection ──────────
    'net.tcp.count[,ESTABLISHED]':                          'tcp_established',
    'net.tcp.count[,SYN_RECV]':                             'tcp_syn_recv',
    'net.tcp.count[,TIME_WAIT]':                            'tcp_time_wait',
    'proc.num[]':                                           'proc_num',
    'proc.num':                                             'proc_num',  # legacy/Zabbix server export
    'system.cpu.switches':                                  'ctx_switches',
    # Universal passive UserParameter (works for both DMZ-firewalled and
    # in-network hosts). Replaces active log.count[/var/log/auth.log,...].
    'auth.fail.count':                                       'auth_fail_count',
    # Legacy active-mode log.count item (still emitted by some Zabbix exports)
    'log.count[/var/log/auth.log,"Failed password",60]':    'auth_fail_count',
    # ── 4 features added for SQL Injection detection (Apache log) ──
    # log.count[] requires the agent's active mode, which is blocked by the
    # DMZ firewall on our test target. We use passive UserParameters that
    # invoke /usr/local/bin/apache_log_count.py instead. The column names
    # are unchanged so the LSTM/XGBoost models work without retraining.
    'apache.sqli.count': 'http_sqli_pattern_count',
    'apache.5xx.count':  'http_5xx_count',
    'apache.4xx.count':  'http_4xx_count',
    'apache.req.rate':   'http_req_rate',
}

# ── Default feature columns for ML ──────────────────────────────────
# 11 base + 6 (TCP/process/auth) + 4 (HTTP-log) = 21 features.
# Order MUST match utils/attack_dataset_seed.FEATURE_COLS exactly because
# the LSTM input layer is shape (window_size, n_features) and a column
# permutation would silently corrupt training/inference.
DEFAULT_FEATURE_COLS = [
    'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
    'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
    'disk_read_rate', 'disk_write_rate', 'net_in_bytes', 'net_out_bytes',
    'tcp_established', 'tcp_syn_recv', 'tcp_time_wait',
    'proc_num', 'ctx_switches', 'auth_fail_count',
    'http_sqli_pattern_count', 'http_5xx_count',
    'http_4xx_count', 'http_req_rate',
]


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline."""
    feature_cols: List[str] = field(default_factory=lambda: list(DEFAULT_FEATURE_COLS))
    window_size: int = 10
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    missing_strategy: str = 'ffill_bfill'
    timestamp_col: str = 'timestamp'
    label_col: str = 'is_anomaly'
    phase_col: str = 'phase'


class ZabbixPreprocessingPipeline:
    """
    Reusable preprocessing pipeline for Zabbix time-series data.

    Supports both training (fit_transform) and inference (transform) modes.
    Can be saved/loaded for production deployment.
    """

    def __init__(self, config: PreprocessingConfig = None):
        self.config = config or PreprocessingConfig()
        self.scaler = StandardScaler()
        self._is_fitted = False
        self._scaling_params: Dict = {}

    def standardize_columns(self, df: pd.DataFrame, column_map: Dict[str, str] = None) -> pd.DataFrame:
        mapping = column_map or ZABBIX_COLUMN_MAP
        existing_cols = {k: v for k, v in mapping.items() if k in df.columns}
        return df.rename(columns=existing_cols)

    def derive_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive computed features from raw Zabbix metrics."""
        df = df.copy()

        if all(c in df.columns for c in ['cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct']):
            df['cpu_total_pct'] = df['cpu_user_pct'] + df['cpu_system_pct'] + df['cpu_iowait_pct']

        if all(c in df.columns for c in ['mem_total_bytes', 'mem_available_bytes']):
            df['mem_used_bytes'] = df['mem_total_bytes'] - df['mem_available_bytes']
            df['mem_used_pct'] = (df['mem_used_bytes'] / df['mem_total_bytes']) * 100

        if all(c in df.columns for c in ['swap_total_bytes', 'swap_free_bytes']):
            df['swap_used_bytes'] = df['swap_total_bytes'] - df['swap_free_bytes']
            df['swap_used_pct'] = np.where(
                df['swap_total_bytes'] > 0,
                (df['swap_used_bytes'] / df['swap_total_bytes']) * 100,
                0
            )

        return df

    def handle_missing(self, df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
        """Apply missing value strategy to feature columns.

        Any feature column declared in ``self.config.feature_cols`` but
        absent from ``df`` is added with value 0 (treated as a baseline-
        normal observation).  This lets us load CSVs that haven't been
        re-seeded with the latest extended features without crashing.
        """
        df = df.copy()
        for col in self.config.feature_cols:
            if col not in df.columns:
                df[col] = 0.0
        available_cols = [c for c in self.config.feature_cols if c in df.columns]

        strategy = self.config.missing_strategy
        if strategy == 'ffill_bfill':
            df[available_cols] = df[available_cols].ffill().bfill()
        elif strategy == 'interpolate':
            df[available_cols] = df[available_cols].interpolate(method='linear', limit_direction='both')
        elif strategy == 'mean':
            df[available_cols] = df[available_cols].fillna(df[available_cols].mean())
        elif strategy == 'zero':
            df[available_cols] = df[available_cols].fillna(0)

        if verbose:
            remaining = df[available_cols].isnull().sum().sum()
            print(f"Missing values after '{strategy}': {remaining}")

        return df

    def parse_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse and sort by timestamp."""
        df = df.copy()
        ts_col = self.config.timestamp_col

        if ts_col in df.columns:
            df[ts_col] = pd.to_datetime(df[ts_col])
            df = df.sort_values(ts_col).reset_index(drop=True)

        return df

    def fit(self, df: pd.DataFrame, verbose: bool = True) -> 'ZabbixPreprocessingPipeline':
        """Fit the scaler on training data."""
        feature_data = df[self.config.feature_cols].values
        self.scaler.fit(feature_data)
        self._is_fitted = True

        self._scaling_params = {
            col: {'mean': self.scaler.mean_[i], 'std': self.scaler.scale_[i]}
            for i, col in enumerate(self.config.feature_cols)
        }

        if verbose:
            print("Scaling parameters fitted:")
            print(f"{'Feature':<20} {'Mean':>12} {'Std':>12}")
            print("-" * 46)
            for col, params in self._scaling_params.items():
                print(f"{col:<20} {params['mean']:>12.4f} {params['std']:>12.4f}")

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform data using fitted scaler."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline not fitted. Call fit() or fit_transform() first.")

        feature_data = df[self.config.feature_cols].values
        return self.scaler.transform(feature_data)

    def create_sequences(self, data: np.ndarray) -> np.ndarray:
        """Create sliding window sequences for LSTM input.

        Returns shape (n_sequences, window_size, n_features).
        """
        sequences = []
        window_size = self.config.window_size
        for i in range(len(data) - window_size + 1):
            sequences.append(data[i : i + window_size])
        return np.array(sequences)

    def align_labels(self, df: pd.DataFrame, n_sequences: int) -> Dict[str, np.ndarray]:
        """Align labels with sequences (use label of last timestep in window)."""
        offset = self.config.window_size - 1
        result = {}

        if self.config.label_col in df.columns:
            result['labels'] = df[self.config.label_col].values[offset:offset + n_sequences]
        if self.config.phase_col in df.columns:
            result['phases'] = df[self.config.phase_col].values[offset:offset + n_sequences]
        if self.config.timestamp_col in df.columns:
            result['timestamps'] = df[self.config.timestamp_col].values[offset:offset + n_sequences]

        return result

    def temporal_split(
        self,
        X: np.ndarray,
        labels: Dict[str, np.ndarray] = None
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Temporal train/val/test split (no shuffle to preserve time order)."""
        n_total = len(X)
        n_train = int(n_total * self.config.train_ratio)
        n_val = int(n_total * self.config.val_ratio)

        splits = {
            'train': {'X': X[:n_train]},
            'val': {'X': X[n_train:n_train + n_val]},
            'test': {'X': X[n_train + n_val:]},
        }

        if labels:
            for key in labels:
                arr = labels[key]
                splits['train'][key] = arr[:n_train]
                splits['val'][key] = arr[n_train:n_train + n_val]
                splits['test'][key] = arr[n_train + n_val:]

        return splits

    def fit_transform_full(
        self,
        df: pd.DataFrame,
        standardize: bool = True,
        derive: bool = True,
        verbose: bool = True
    ) -> Dict:
        """Full pipeline: standardize → derive → handle missing → fit → scale → sequence → split."""
        if verbose:
            print("=" * 65)
            print("   ZabbixPreprocessingPipeline — Full Fit-Transform")
            print("=" * 65)

        if standardize:
            df = self.standardize_columns(df)
            if verbose:
                print(f"\n[1/6] Standardized column names")

        df = self.parse_timestamp(df)
        if verbose:
            print(f"[2/6] Parsed timestamps, sorted by time")

        if derive:
            df = self.derive_features(df)
            if verbose:
                print(f"[3/6] Derived computed features (mem_used_pct, swap_used_pct, etc.)")

        df = self.handle_missing(df)
        if verbose:
            print(f"[4/6] Handled missing values (strategy: {self.config.missing_strategy})")

        self.fit(df, verbose=False)
        scaled_data = self.transform(df)
        if verbose:
            print(f"[5/6] Apply StandardScaler and transformed {scaled_data.shape}")

        X_sequences = self.create_sequences(scaled_data)
        labels = self.align_labels(df, len(X_sequences))
        if verbose:
            print(f"[6/6] Created {X_sequences.shape[0]:,} sequences of shape {X_sequences.shape[1:]} ")

        splits = self.temporal_split(X_sequences, labels)

        if verbose:
            print(f"\n{'Split':<8} {'Samples':>10} {'Shape':>25}")
            print("-" * 45)
            for split_name, data in splits.items():
                print(f"{split_name:<8} {len(data['X']):>10,} {str(data['X'].shape):>25}")
            print("\n Pipeline complete!")

        return {
            'splits': splits,
            'df_processed': df,
            'config': self.config,
        }

    def transform_inference(
        self,
        df: pd.DataFrame,
        standardize: bool = True,
        derive: bool = True,
        return_sequences: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, pd.DataFrame]]:
        """Transform new data for inference (without fitting).

        Use this for data fetched from Zabbix API in production.
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline not fitted. Load a saved pipeline or call fit_transform_full() first.")

        if standardize:
            df = self.standardize_columns(df)
        df = self.parse_timestamp(df)
        if derive:
            df = self.derive_features(df)
        df = self.handle_missing(df)

        scaled_data = self.transform(df)

        if return_sequences:
            sequences = self.create_sequences(scaled_data)
            return sequences, df

        return scaled_data, df

    def save(self, path: Union[str, Path]) -> None:
        """Save fitted pipeline to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'config': self.config,
                'scaler': self.scaler,
                'is_fitted': self._is_fitted,
                'scaling_params': self._scaling_params,
            }, f)
        print(f"Pipeline saved to {path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'ZabbixPreprocessingPipeline':
        """Load a saved pipeline."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        pipeline = cls(config=data['config'])
        pipeline.scaler = data['scaler']
        pipeline._is_fitted = data['is_fitted']
        pipeline._scaling_params = data['scaling_params']
        print(f"Pipeline loaded from {path}")
        return pipeline

    def get_info(self) -> Dict:
        """Get pipeline info for debugging."""
        return {
            'is_fitted': self._is_fitted,
            'feature_cols': self.config.feature_cols,
            'window_size': self.config.window_size,
            'split_ratios': {
                'train': self.config.train_ratio,
                'val': self.config.val_ratio,
                'test': self.config.test_ratio,
            },
            'scaling_params': self._scaling_params if self._is_fitted else None,
        }
