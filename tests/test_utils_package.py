#!/usr/bin/env python3
"""Test script to verify utils package imports"""

import sys
import os

# Add to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src'))

print("=" * 70)
print("Testing Utils Package Imports")
print("=" * 70)

print("\n1. Testing synthetic_dataset_seed imports...")
try:
    from utils.synthetic_dataset_seed import (
        create_base_dataframe,
        seed_data_update_user_activities,
        USER_PROFILES,
        ACTIVITY_GENERATORS,
    )
    print("   ✓ synthetic_dataset_seed functions imported successfully")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

print("\n2. Testing visualization_utils imports...")
try:
    from utils.visualization_utils import (
        plot_zabbix_timeseries,
        plot_feature_distributions,
        plot_correlation_heatmap,
    )
    print("   ✓ visualization_utils functions imported successfully")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

print("\n3. Testing package-level imports...")
try:
    from utils import (
        create_base_dataframe,
        plot_zabbix_timeseries,
        USER_PROFILES,
    )
    print("   ✓ Package-level imports work correctly")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

print("\n4. Checking available profiles...")
print(f"   Available profiles: {list(USER_PROFILES.keys())}")

print("\n5. Checking available activities...")
print(f"   Available activities: {list(ACTIVITY_GENERATORS.keys())}")

print("\n6. Creating test DataFrame...")
try:
    df = create_base_dataframe(num_days=1, show_summary=False)
    print(f"   ✓ Base DataFrame created with shape {df.shape}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

print("\n7. Seeding with synthetic data...")
try:
    df_seeded = seed_data_update_user_activities(
        df,
        fixed_profile='developer',
        seed_all=True,
        apply_micro_bursts=False,
    )
    print(f"   ✓ Synthetic data seeded successfully")
    print(f"     - Shape: {df_seeded.shape}")
    print(f"     - Phases: {df_seeded['phase'].nunique()} unique")
    print(f"     - Phase distribution:\n{df_seeded['phase'].value_counts().to_string()}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

print("\n" + "=" * 70)
print("✅ All tests passed successfully!")
print("=" * 70)
