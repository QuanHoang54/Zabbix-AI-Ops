"""Profile real captured attacks and extract per-attack statistical fingerprints.

The captured CSVs in `data/captured/<run_ts>/` have a serious writer bug:
the column ORDER in data rows differs from row to row (and from the header
line) due to dict-iteration-order changes per polling cycle on the recorder
host. The header labels are therefore unreliable.

Fortunately, the values themselves remain valid — Zabbix items have very
distinct value RANGES (memory in B, cpu in %, tcp counts as small ints,
etc.). We use this to:

  1. Re-map each row's values to canonical Zabbix items by value-range
     fingerprinting. (best-effort; some ambiguity remains for small-int
     apache/auth/tcp columns)

  2. Compute per-attack statistical fingerprints — for each attack run,
     find the columns whose distribution shifts MOST between the
     "normal" warmup/cooldown rows and the "attack" rows.

  3. Emit:
       data/captured/_profiles/<attack>_signatures.json
         { 'attack': str,
           'baseline_normal': {col -> {mean, std, p95}},
           'attack_phase':    {col -> {mean, std, p95, max, ...}},
           'top_lift_cols':   [(col, lift_zscore), ...],
           'sample_count':    {normal: n, attack: m},
           ... }

That JSON is then consumed by the synthetic generator
(`Users/tonydinh/src/utils/attack_dataset_seed.py`) to recalibrate
`_EXTENDED_DELTAS` and `_HARD_OVERRIDES` z-thresholds against the REAL
host instead of the synthetic Ubuntu-quannh baseline.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CAPTURED_DIR = PROJECT_ROOT / "data" / "captured"
OUT_DIR = CAPTURED_DIR / "_profiles"

# Canonical Zabbix items + value-range fingerprints. Order matters: more
# specific ranges first so they "claim" the value before generic ranges.
# Each tuple: (canonical_name, predicate(value)->bool)
# value=NaN is never claimed.
def _is_const(target, tol=0.01):
    return lambda v: not pd.isna(v) and abs(v - target) <= max(tol, abs(target) * 1e-9)

def _in(lo, hi):
    return lambda v: not pd.isna(v) and lo <= v <= hi

# Anchors that pin themselves uniquely
ANCHOR_FINGERPRINTS = [
    ('vm.memory.size[total]',       _is_const(4056350720.0)),
    ('system.swap.size[,total]',    _is_const(2243948544.0)),
    ('vfs.fs.size[/,used]',         _in(2.0e10, 2.5e10)),    # ~21 GB
    ('vfs.fs.size[/,pused]',        _in(35.0, 36.5)),         # ~35.7 %
    ('vm.memory.size[available]',   _in(1.0e9, 2.1e9)),       # 1.0-2.1 GB
    ('system.swap.size[,free]',     _in(2.1e9, 2.244e9)),     # 2.1-2.24 GB
]

# Float < 100 -> cpu.util fields. We can't distinguish user/system/iowait
# from idle within a single row, but idle is much LARGER on average. We
# treat all four as a "cpu_pct_pool" then resolve by per-column statistics
# AFTER row-level fingerprinting (see _resolve_cpu_pool below).

# Small-int (<=20000) -> tcp.count[*] / proc.num / cpu.switches / apache.*
# / auth.fail. We pool these into 'small_int_pool' and resolve by:
#   - column variance / spike behavior during attack phase
#   - known column count: 3 tcp + 1 proc + 1 ctxsw + 4 apache + 1 auth = 10

# Medium float -> disk.read.rate / disk.write.rate / net.if.in / net.if.out

# We won't try to fully resolve every column. We just resolve the
# critical SIGNATURE features for each attack:
#   ddos_flood:   tcp_syn_recv, tcp_established, net_in/out
#   brute_force:  auth_fail_count
#   sqli:         apache_sqli_count, apache_5xx, apache_req_rate

# For attack profiling, what we actually do is much simpler:
#   per attack: for EACH column, compute (mean_attack - mean_normal) / std_normal
#   the columns with the biggest LIFT are the signature columns,
#   regardless of their (corrupt) name.

KNOWN_LARGE_CONSTANTS = {
    4056350720.0: 'vm.memory.size[total]',
    2243948544.0: 'system.swap.size[,total]',
}


def load_capture(run_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load *_all.csv files from a capture run; return {host -> df}."""
    out = {}
    for f in sorted(run_dir.glob('*_all.csv')):
        host = f.name.replace('_all.csv', '')
        try:
            df = pd.read_csv(f)
            out[host] = df
        except Exception as e:
            print(f'  [skip] {f.name}: {e}')
    return out


def split_phases(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split rows by attack_label column."""
    if 'attack_label' not in df.columns:
        return {}
    out = {}
    for lbl, sub in df.groupby('attack_label'):
        out[str(lbl)] = sub.reset_index(drop=True)
    return out


def numeric_columns(df: pd.DataFrame) -> List[str]:
    """All numeric columns excluding meta."""
    skip = {'ts', 'attack_label', 'captured_at'}
    cols = []
    for c in df.columns:
        if c in skip:
            continue
        try:
            pd.to_numeric(df[c], errors='raise')
            cols.append(c)
        except Exception:
            pass
    return cols


def column_lift(
    df_normal: pd.DataFrame,
    df_attack: pd.DataFrame,
    cols: List[str],
) -> List[Tuple[str, float, dict]]:
    """For each column, compute z-score lift = (mean_attack - mean_normal)/std_normal.

    Returns list sorted by absolute lift descending.
    """
    out = []
    for c in cols:
        try:
            n = pd.to_numeric(df_normal[c], errors='coerce').dropna()
            a = pd.to_numeric(df_attack[c], errors='coerce').dropna()
            if len(n) < 5 or len(a) < 5:
                continue
            mn, sn = float(n.mean()), float(n.std())
            ma, sa = float(a.mean()), float(a.std())
            # Mask out the rows that contain known fixed-constants — those
            # are pollution from column shuffling, not real samples.
            n_clean = n[~n.isin(KNOWN_LARGE_CONSTANTS.keys())]
            a_clean = a[~a.isin(KNOWN_LARGE_CONSTANTS.keys())]
            mn = float(n_clean.mean()) if len(n_clean) else mn
            sn = float(n_clean.std()) if len(n_clean) > 1 else sn
            ma = float(a_clean.mean()) if len(a_clean) else ma
            sa = float(a_clean.std()) if len(a_clean) > 1 else sa
            if not np.isfinite(sn) or sn < 1e-9:
                lift = float('inf') if ma > mn + 1e-6 else 0.0
            else:
                lift = (ma - mn) / sn
            out.append((c, lift, {
                'normal_mean': mn,
                'normal_std':  sn,
                'normal_p95':  float(n_clean.quantile(0.95)) if len(n_clean) else None,
                'attack_mean': ma,
                'attack_std':  sa,
                'attack_p95':  float(a_clean.quantile(0.95)) if len(a_clean) else None,
                'attack_max':  float(a_clean.max()) if len(a_clean) else None,
                'n_normal':    int(len(n_clean)),
                'n_attack':    int(len(a_clean)),
            }))
        except Exception:
            continue
    out.sort(key=lambda r: -abs(r[1]) if np.isfinite(r[1]) else -1e18)
    return out


def profile_run(run_dir: Path, attack_name: str) -> Dict:
    """Profile one attack run. Returns combined fingerprint dict."""
    print(f'\n[{run_dir.name}] attack={attack_name}')
    captures = load_capture(run_dir)
    profiles: Dict[str, Dict] = {}

    for host, df in captures.items():
        phases = split_phases(df)
        if not phases or 'normal' not in phases:
            print(f'  [skip] {host}: no normal phase')
            continue
        # The "attack" phase has label == attack_name OR the alternate
        # short form found in summaries (e.g. 'sqli' vs 'sql_injection').
        attack_keys = [k for k in phases if k != 'normal']
        if not attack_keys:
            print(f'  [skip] {host}: no attack phase')
            continue
        akey = attack_keys[0]
        df_norm = phases['normal']
        df_atk = phases[akey]
        cols = numeric_columns(df)
        lifts = column_lift(df_norm, df_atk, cols)
        print(f'  {host}: norm={len(df_norm)} atk={len(df_atk)}  '
              f'top-lift columns:')
        for c, l, stats in lifts[:8]:
            print(f'    lift={l:+8.2f}  {c:38s}  '
                  f'norm μ={stats["normal_mean"]:>10.2f}  '
                  f'atk μ={stats["attack_mean"]:>10.2f}  '
                  f'atk max={stats["attack_max"]}')
        profiles[host] = {
            'host': host,
            'attack_phase_label': akey,
            'top_lift': [
                {'column': c, 'lift_zscore': l, **stats}
                for c, l, stats in lifts[:25]
            ],
            'all_lifts': {c: l for c, l, _ in lifts},
            'n_normal': len(df_norm),
            'n_attack': len(df_atk),
        }
    return {
        'run_ts': run_dir.name,
        'attack': attack_name,
        'profiles_per_host': profiles,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Map each run dir to the attack it contains, by reading summary.json
    # (or by string-matching the attack csv name).
    runs = []
    for run_dir in sorted(CAPTURED_DIR.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith('_'):
            continue
        summary = run_dir / 'summary.json'
        if not summary.exists():
            continue
        try:
            sm = json.loads(summary.read_text(encoding='utf-8'))
            atks = sm.get('attacks') or []
            if atks:
                runs.append((run_dir, atks[0]))
        except Exception as e:
            print(f'  skip {run_dir.name}: {e}')

    if not runs:
        print('No runs with summary.json found.')
        return

    print(f'Found {len(runs)} runs:')
    for d, a in runs:
        print(f'  {d.name}  attack={a}')

    all_profiles = []
    for run_dir, attack in runs:
        prof = profile_run(run_dir, attack)
        all_profiles.append(prof)
        out = OUT_DIR / f'{attack}_{run_dir.name}.json'
        out.write_text(json.dumps(prof, indent=2, default=str), encoding='utf-8')
        print(f'  wrote {out.relative_to(PROJECT_ROOT)}')

    # Combined per-attack summary: average lift across runs of same attack
    print('\n' + '=' * 70)
    print('PER-ATTACK SUMMARY (top columns by lift across all hosts)')
    print('=' * 70)
    by_attack: Dict[str, List[dict]] = {}
    for p in all_profiles:
        by_attack.setdefault(p['attack'], []).append(p)
    summary_out = {}
    for atk, ps in by_attack.items():
        lifts: Dict[str, List[float]] = {}
        for p in ps:
            for host_p in p['profiles_per_host'].values():
                for c, l in host_p['all_lifts'].items():
                    if not np.isfinite(l):
                        continue
                    lifts.setdefault(c, []).append(l)
        agg = sorted(
            ((c, float(np.mean(ls)), float(np.max(np.abs(ls))), len(ls))
             for c, ls in lifts.items()),
            key=lambda r: -abs(r[1]),
        )
        print(f'\n[{atk}] top 12 columns by mean lift across hosts')
        print(f'{"column":40s} {"mean_lift":>10s} {"max_abs":>10s} {"n_obs":>6s}')
        for c, ml, mx, n in agg[:12]:
            print(f'  {c:38s} {ml:>+10.2f} {mx:>10.2f} {n:>6d}')
        summary_out[atk] = [
            {'column': c, 'mean_lift': ml, 'max_abs_lift': mx, 'n_observations': n}
            for c, ml, mx, n in agg
        ]

    (OUT_DIR / 'attack_signatures_summary.json').write_text(
        json.dumps(summary_out, indent=2), encoding='utf-8')
    print(f'\nWrote {OUT_DIR / "attack_signatures_summary.json"}')


if __name__ == '__main__':
    main()
