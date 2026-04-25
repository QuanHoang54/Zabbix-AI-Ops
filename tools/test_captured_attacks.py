"""Salvage corrupted captured CSVs and evaluate XGB v7 on them.

The Linux orchestrator's recorder has a column-shuffle bug (see
/memories/repo/zabbix_middleware_rewrite.md). We salvage by:

  1. Loading <run>/<host>_all.csv (raw 2-second cadence, mixed normal+attack).
  2. Filtering rows where canonical anchors land in the right columns:
       - vm.memory.size[total]    ≈ 4056350720
       - system.swap.size[,total] == 2243948544
       - system.cpu.util[,idle]   ∈ [0, 100]
       - net.tcp.count[,ESTABLISHED] < 100000
       - apache.req.rate          < 100000
     If any check fails for a row, the row is dropped.
  3. Downsampling 2 s → 60 s by groupby-floor(60s).mean() to match the
     model's training cadence.
  4. Splitting by attack_label and running the same evaluate() pipeline as
     _test_real_labeled.py against LSTM v2 + XGBoost v7.

Outputs per attack-label slice:
  - n_rows / n_windows / detection rate
  - XGBoost vote distribution (post-gate + raw)
  - correct-class rate vs the recorded attack_label
"""
from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.middleware.predictor import (
    SeveritySmoother, classify_attack, load_artifacts, load_classifier,
    load_model, load_scaler, predict, preprocess,
)

CAPTURED_DIR = PROJECT_ROOT / "data" / "captured"
CLEAN_DIR = CAPTURED_DIR / "_clean"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Optional: a single consolidated, pre-cleaned CSV (recorder bug fixed).
# If present, we use it instead of scanning per-run dirs.
CONSOLIDATED = CAPTURED_DIR / "all.csv"

# Map orchestrator's attack_label values → XGB class names
ATTACK_LABEL_MAP = {
    "ddos": "ddos_flood",
    "brute_force": "brute_force",
    "sqli": "sql_injection",
    "normal": "normal",
}

# Anchor checks (row passes only if ALL hold)
MEM_TOTAL = 4056350720.0
SWAP_TOTAL = 2243948544.0


def salvage_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where the column-shuffle bug placed wrong values in anchor cols."""
    n0 = len(df)
    mem = pd.to_numeric(df.get('vm.memory.size[total]'), errors='coerce')
    swp = pd.to_numeric(df.get('system.swap.size[,total]'), errors='coerce')
    idle = pd.to_numeric(df.get('system.cpu.util[,idle]'), errors='coerce')
    est = pd.to_numeric(df.get('net.tcp.count[,ESTABLISHED]'), errors='coerce')
    req = pd.to_numeric(df.get('apache.req.rate'), errors='coerce')

    mask = (
        (mem.between(MEM_TOTAL * 0.999, MEM_TOTAL * 1.001))
        & (swp == SWAP_TOTAL)
        & (idle.between(0, 100))
        & (est.between(0, 100000))
        & (req.between(0, 100000))
    )
    out = df.loc[mask].copy().reset_index(drop=True)
    print(f"    salvage: {n0} rows → {len(out)} clean ({100*len(out)/n0:.1f}% kept)")
    return out


def downsample_60s(df: pd.DataFrame) -> pd.DataFrame:
    """Group raw 2-s rows into 60-s buckets (mean of numerics, mode of label)."""
    df = df.copy()
    df['ts'] = pd.to_datetime(df['ts'])
    df['_bucket'] = df['ts'].dt.floor('60s')
    num_cols = [c for c in df.columns if c not in ('ts', '_bucket', 'attack_label', 'captured_at')]
    agg = df.groupby('_bucket')[num_cols].mean().reset_index()
    # Carry attack_label as the most common label per bucket
    label = df.groupby('_bucket')['attack_label'].agg(lambda s: s.mode().iat[0])
    agg['attack_label'] = label.values
    agg = agg.rename(columns={'_bucket': 'ts'})
    return agg


def evaluate_slice(df: pd.DataFrame, model, scaler, classifier, artifacts, device):
    feature_cols = artifacts["feature_cols"]
    window_size = artifacts["hyperparameters"]["window_size"]
    thresholds = artifacts["thresholds"]

    sequences, df_proc = preprocess(df, scaler, feature_cols, window_size)
    if len(sequences) == 0:
        return {"error": f"not enough rows ({len(df)} < window_size+1)"}

    raw_arr = df_proc[feature_cols].to_numpy()
    sequences_raw = np.array([raw_arr[i:i + window_size]
                              for i in range(len(raw_arr) - window_size + 1)])

    raw = predict(model, sequences, device, thresholds)
    smoother = SeveritySmoother(window=3, min_hits=2)
    smoothed = [smoother.smooth(p) for p in raw]
    sm_counts = Counter(p["severity"] for p in smoothed)
    scores = np.array([p["anomaly_score"] for p in raw])

    anom_idx = [i for i, p in enumerate(raw) if p["is_anomaly"]]
    attack_votes = Counter()
    raw_attack_votes = Counter()
    confs = []
    gated = 0
    if classifier is not None and anom_idx:
        seqs_anom = sequences[anom_idx]
        seqs_raw_anom = sequences_raw[anom_idx]
        atk = classify_attack(classifier, model, seqs_anom, device,
                              feature_cols, sequences_raw=seqs_raw_anom)
        for r in atk:
            attack_votes[r["attack_type"]] += 1
            raw_attack_votes[r.get("raw_attack_type", r["attack_type"])] += 1
            confs.append(r["confidence"])
            if not r.get("signature_match", True):
                gated += 1

    return {
        "n_rows": len(df),
        "n_windows": len(sequences),
        "n_anom": len(anom_idx),
        "score_max": float(scores.max()),
        "score_mean": float(scores.mean()),
        "smoothed_sev": dict(sm_counts),
        "attack_votes": dict(attack_votes),
        "raw_attack_votes": dict(raw_attack_votes),
        "gated": gated,
        "avg_conf": float(np.mean(confs)) if confs else None,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts = load_artifacts()
    model = load_model(artifacts, device=device)
    scaler = load_scaler()
    classifier = load_classifier()

    print("=" * 80)
    print("Captured-Attack Real-Data Test (XGB v7 + LSTM v2)")
    print(f"  Thresholds W/H/D : {artifacts['thresholds']['warning']:.4f} / "
          f"{artifacts['thresholds']['high']:.4f} / {artifacts['thresholds']['disaster']:.4f}")
    print(f"  XGB classes      : {len(classifier.attack_types)}")
    print("=" * 80)

    if CONSOLIDATED.exists():
        print(f"\nUsing consolidated capture: {CONSOLIDATED}")
        df = pd.read_csv(CONSOLIDATED)
        df['ts'] = pd.to_datetime(df['ts'])
        df = df.sort_values('ts').reset_index(drop=True)
        print(f"  rows={len(df)}  labels={df['attack_label'].value_counts().to_dict()}")
        # Keep native cadence (file is already clean — skip salvage filter)
        per_attack_summary: dict = {}
        overall_correct = 0
        overall_attack_windows = 0
        for label in df['attack_label'].unique():
            slice_df = df[df['attack_label'] == label].reset_index(drop=True)
            if len(slice_df) < 11:
                print(f"  [{label:12}] {len(slice_df)} rows \u2014 skipped")
                continue
            res = evaluate_slice(slice_df.copy(), model, scaler,
                                 classifier, artifacts, device)
            if 'error' in res:
                print(f"  [{label:12}] {res['error']}")
                continue
            expected_class = ATTACK_LABEL_MAP.get(label, label)
            votes = res['attack_votes']
            total = sum(votes.values())
            correct = votes.get(expected_class, 0)
            pct = 100 * correct / total if total else 0.0
            print(f"\n  [{label:12}] rows={res['n_rows']:3d} windows={res['n_windows']:3d}  "
                  f"anom={res['n_anom']:3d}/{res['n_windows']:3d}")
            print(f"               smoothed_sev: {res['smoothed_sev']}")
            print(f"               XGB votes (post-gate): {votes}")
            print(f"               raw votes (pre-gate):  {res['raw_attack_votes']}  gated={res['gated']}")
            print(f"               expected={expected_class!r}  correct={correct}/{total} = {pct:.1f}%  "
                  f"avg_conf={res['avg_conf']:.3f}" if res['avg_conf'] else
                  f"               expected={expected_class!r}  correct={correct}/{total} = {pct:.1f}%")
            if label != 'normal':
                overall_correct += correct
                overall_attack_windows += total
                per_attack_summary.setdefault(expected_class, [0, 0])
                per_attack_summary[expected_class][0] += correct
                per_attack_summary[expected_class][1] += total
        print("\n" + "=" * 80)
        print("SUMMARY (attack windows only, post-gate)")
        print("=" * 80)
        for cls, (c, t) in sorted(per_attack_summary.items()):
            pct = 100 * c / t if t else 0.0
            print(f"  {cls:15} correct={c:3d}/{t:3d} = {pct:.1f}%")
        if overall_attack_windows:
            print(f"  {'TOTAL':15} correct={overall_correct}/{overall_attack_windows} "
                  f"= {100*overall_correct/overall_attack_windows:.1f}%")
        print("=" * 80)
        return

    runs = sorted([d for d in CAPTURED_DIR.iterdir()
                   if d.is_dir() and not d.name.startswith('_')])

    overall_correct = 0
    overall_attack_windows = 0
    per_attack_summary: dict = {}

    for run in runs:
        all_files = sorted(run.glob("*_all.csv"))
        if not all_files:
            continue
        for f in all_files:
            host = f.stem.replace("_all", "")
            print(f"\n[{run.name}] host={host}  file={f.name}")
            df = pd.read_csv(f)
            if 'attack_label' not in df.columns or len(df) < 30:
                print("    skip: no attack_label or too few rows")
                continue

            cleaned = salvage_rows(df)
            if len(cleaned) < 20:
                print("    skip: too few rows after salvage")
                continue

            # Keep native 2s cadence — captures are too short for 60s resample.
            # 10-step window = 20s observation, still gives meaningful anomaly
            # signal even though model trained at 60s cadence (rate features
            # are events-per-second so cadence-independent).
            ds = cleaned.copy()
            ds['ts'] = pd.to_datetime(ds['ts'])
            ds = ds.sort_values('ts').reset_index(drop=True)
            print(f"    using native 2s cadence: {len(ds)} rows  labels={dict(ds['attack_label'].value_counts())}")

            ds.to_csv(CLEAN_DIR / f"{run.name}_{host}_clean2s.csv", index=False)

            # Slice by attack_label
            for label in ds['attack_label'].unique():
                slice_df = ds[ds['attack_label'] == label].reset_index(drop=True)
                if len(slice_df) < 11:
                    print(f"      [{label:12}] {len(slice_df)} rows — skipped (need >=11)")
                    continue
                res = evaluate_slice(slice_df.copy(), model, scaler,
                                     classifier, artifacts, device)
                if "error" in res:
                    print(f"      [{label:12}] {res['error']}")
                    continue

                expected_class = ATTACK_LABEL_MAP.get(label, label)
                votes = res["attack_votes"]
                total = sum(votes.values())
                correct = votes.get(expected_class, 0)
                pct = 100 * correct / total if total else 0.0
                print(f"      [{label:12}] rows={res['n_rows']:3d} windows={res['n_windows']:3d}  "
                      f"anom={res['n_anom']:3d}/{res['n_windows']:3d}  "
                      f"smoothed_sev={res['smoothed_sev']}")
                print(f"                    XGB votes (post-gate): {votes}")
                print(f"                    raw votes:             {res['raw_attack_votes']}  gated={res['gated']}")
                print(f"                    expected={expected_class!r}  correct={correct}/{total} = {pct:.1f}%  "
                      f"avg_conf={res['avg_conf']:.3f}" if res['avg_conf'] else
                      f"                    expected={expected_class!r}  correct={correct}/{total} = {pct:.1f}%")

                if label != 'normal':
                    overall_correct += correct
                    overall_attack_windows += total
                    per_attack_summary.setdefault(expected_class, [0, 0])
                    per_attack_summary[expected_class][0] += correct
                    per_attack_summary[expected_class][1] += total

    print("\n" + "=" * 80)
    print("SUMMARY (attack windows only, post-gate, across all captures)")
    print("=" * 80)
    for cls, (c, t) in sorted(per_attack_summary.items()):
        pct = 100 * c / t if t else 0.0
        print(f"  {cls:15} correct={c:3d}/{t:3d} = {pct:.1f}%")
    if overall_attack_windows:
        print(f"  {'TOTAL':15} correct={overall_correct}/{overall_attack_windows} "
              f"= {100*overall_correct/overall_attack_windows:.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
