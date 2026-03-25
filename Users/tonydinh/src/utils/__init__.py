"""
Zabbix Monitoring Utilities Package

Complete utilities for synthetic Zabbix data generation and visualization.

Modules
=======
- visualization_utils: Plotting functions (timeseries, distributions, heatmaps, etc.)
- synthetic_dataset_seed: Synthetic data generation with user profiles and activity patterns

Quick Usage
===========

Data Generation:
    from utils.synthetic_dataset_seed import create_base_dataframe, seed_data_update_user_activities
    
    df = create_base_dataframe(num_days=7, start="2024-01-01")
    df = seed_data_update_user_activities(df, fixed_profile='developer')

Visualization:
    from utils.visualization_utils import plot_zabbix_timeseries
    
    plot_zabbix_timeseries(df, start_time='2024-01-02', end_time='2024-01-03')

Import All:
    from utils import *  # All functions available at package level
"""
###### Common 
from .common_utils import (
      PROJECT_ROOT,
      DATA_FOLDER,
      ZABBIX_COLUMN_MAP,
      load_zabbix_csv,
)

# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

from .visualization_utils import (
    plot_feature_distributions,
    plot_zabbix_timeseries,
    plot_correlation_heatmap,
    plot_phase_overview,
    generate_feature_summary_table,
)

# ══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC DATASET GENERATION
# ══════════════════════════════════════════════════════════════════════════════

from .synthetic_dataset_seed import (
    # Constants
    MEM_TOTAL,
    SWAP_TOTAL,
    DISK_TOTAL_USED_BASE,
    DISK_TOTAL,
    compute_derived_constants,
    # Activity Generators
    gen_idle_background,
    gen_user_login,
    gen_browsing_coding,
    gen_package_update,
    gen_file_operations,
    gen_logout_cooldown,
    gen_backup_rsync,
    gen_heavy_compute,
    gen_large_download,
    # User Profiles & Activity Registry
    USER_PROFILES,
    ACTIVITY_GENERATORS,
    # Micro-burst utilities
    DEFAULT_BURST_CONFIG,
    # Main functions
    seed_data_update_user_activities,
    create_base_dataframe,
    validate_synthetic_vs_real
)

# ══════════════════════════════════════════════════════════════════════════════
# ZABBIX API & TRAPPER INTEGRATION
# ══════════════════════════════════════════════════════════════════════════════

from .zabbix_api import (
    ZabbixAPIClient,
    ZABBIX_MONITOR_ITEM_KEYS,
    send_to_zabbix_batch,
)

__all__ = [
    # Visualization
    'plot_feature_distributions',
    'plot_zabbix_timeseries',
    'plot_correlation_heatmap',
    'plot_phase_overview',
    'generate_feature_summary_table',
    # Synthetic data generation
    'create_base_dataframe',
    'seed_data_update_user_activities',
    'USER_PROFILES',
    'ACTIVITY_GENERATORS',
    'DEFAULT_BURST_CONFIG',
    # Activity generators
    'gen_idle_background',
    'gen_user_login',
    'gen_browsing_coding',
    'gen_package_update',
    'gen_file_operations',
    'gen_logout_cooldown',
    'gen_backup_rsync',
    'gen_heavy_compute',
    'gen_large_download',
    # Constants
    'MEM_TOTAL',
    'SWAP_TOTAL',
    'DISK_TOTAL_USED_BASE',
    'DISK_TOTAL',
    # Zabbix API & Trapper
    'ZabbixAPIClient',
    'ZABBIX_MONITOR_ITEM_KEYS',
    'send_to_zabbix_batch',
]

__version__ = '1.0.0'
__author__ = 'Zabbix AIOps Team'
