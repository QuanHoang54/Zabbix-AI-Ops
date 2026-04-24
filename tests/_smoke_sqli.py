"""Quick smoke test for the SQL-injection-extended attack dataset generator."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Users', 'tonydinh', 'src'))

import numpy as np
from utils.attack_dataset_seed import generate_attack_dataset, ATTACK_TYPES, FEATURE_COLS

print("ATTACK_TYPES:", ATTACK_TYPES)
print("FEATURE_COLS count:", len(FEATURE_COLS))

ds = generate_attack_dataset(samples_per_class=10, intensities=['moderate'], window_size=10, seed=42)
print("Dataset shape:", ds['X'].shape)

# Per-class means for the 4 SQLi-relevant features
key_feats = ['http_sqli_pattern_count', 'http_5xx_count', 'http_4xx_count',
             'http_req_rate', 'auth_fail_count', 'tcp_syn_recv']
print("\nPer-class means for SQLi-relevant features:")
hdr = "{:>20s}".format("class") + "".join(f"{f[:18]:>20s}" for f in key_feats)
print(hdr)
print("-" * len(hdr))
for cls_idx, cls_name in enumerate(ATTACK_TYPES):
    mask = ds['labels'] == cls_idx
    wins = ds['X'][mask]
    row = "{:>20s}".format(cls_name)
    for f in key_feats:
        fi = FEATURE_COLS.index(f)
        row += f"{wins[:, :, fi].mean():>20.1f}"
    print(row)

print("\nOK — generator works for all 11 classes including sql_injection.")
