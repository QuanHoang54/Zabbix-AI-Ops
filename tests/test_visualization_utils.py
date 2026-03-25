#!/usr/bin/env python3
"""Test script for visualization_utils.py"""

print("=" * 60)
print("Testing visualization_utils.py")
print("=" * 60)

print("\n1. Testing imports...")
try:
    import matplotlib.pyplot as plt
    print("   ✓ matplotlib imported successfully")
except ImportError as e:
    print(f"   ✗ matplotlib error: {e}")

try:
    import pandas as pd
    print("   ✓ pandas imported successfully")
except ImportError as e:
    print(f"   ✗ pandas error: {e}")

try:
    import seaborn as sns
    print("   ✓ seaborn imported successfully")
except ImportError as e:
    print(f"   ✗ seaborn error: {e}")

try:
    import numpy as np
    print("   ✓ numpy imported successfully")
except ImportError as e:
    print(f"   ✗ numpy error: {e}")

print("\n2. Loading visualization_utils.py...")
try:
    vis_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Users', 'tonydinh', 'src', 'utils', 'visualization_utils.py')
    with open(vis_path, 'r', encoding='utf-8') as f:
        code = f.read()
    exec(code)
    print("   ✓ File executed successfully!")
except Exception as e:
    print(f"   ✗ Error: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Test complete!")
print("=" * 60)
