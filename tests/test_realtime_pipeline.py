#!/usr/bin/env python3
"""
ZabbixAIOps Middleware — Realtime Simulation Test

Runs the full prediction pipeline every 60 seconds using simulated data.
No Zabbix server required — uses dry_run mode for zabbix_sender.

Usage:
    python test_realtime_pipeline.py                   # default: 60s interval, dry_run
    python test_realtime_pipeline.py --interval 30     # custom interval
    python test_realtime_pipeline.py --max-iter 5      # stop after 5 iterations
    python test_realtime_pipeline.py --live             # connect to real Zabbix (dry_run sender)
    python test_realtime_pipeline.py --live --send      # connect to real Zabbix + send for real

On the Zabbix machine, update ZABBIX_CONFIG below and run with --live --send.
"""

import sys
import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pickle
from datetime import datetime, timedelta

# ── Add project src to path ───────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
SRC_DIR = os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src')
sys.path.insert(0, SRC_DIR)

from utils.common_utils import ZABBIX_COLUMN_MAP
from utils.zabbix_api import ZabbixAPIClient, ZABBIX_MONITOR_ITEM_KEYS, send_to_zabbix_batch


# Pickle compatibility — must be at module level before unpickling
class PreprocessingConfig:
    def __init__(self, feature_cols, window_size):
        self.feature_cols = feature_cols
        self.window_size = window_size

# ══════════════════════════════════════════════════════════════════
# CONFIGURATION — edit when deploying to Zabbix machine
# ══════════════════════════════════════════════════════════════════
ZABBIX_CONFIG = {
    'server_url':   'http://192.168.8.147',
    'api_user':     'Admin',
    'api_password':  'zabbix',
    'hostname':     'Ubuntu-quannh',
    'sender_ip':    '192.168.8.147',
    'sender_port':  10051,
    'trapper_keys': {
        'anomaly_score':  'ai.anomaly.score',
        'severity':       'ai.anomaly.severity',
        'severity_code':  'ai.anomaly.severity_code',
        'details':        'ai.anomaly.details',
    },
    'cooldown_seconds': 60,
    'fetch_minutes':    10,
}

SEVERITY_MAP = {
    'Normal':   {'zabbix_severity': 0, 'action': 'No action needed'},
    'Warning':  {'zabbix_severity': 2, 'action': 'Monitor closely'},
    'High':     {'zabbix_severity': 4, 'action': 'Immediate investigation required'},
    'Disaster': {'zabbix_severity': 5, 'action': 'Critical — escalate immediately'},
}

# ── Paths ─────────────────────────────────────────────────────────
USER_DIR     = os.path.join(PROJECT_ROOT, 'Users', 'tonydinh')
MODEL_DIR    = os.path.join(USER_DIR, 'models')
MODEL_PATH   = os.path.join(MODEL_DIR, 'lstm_autoencoder_best.pt')
PIPELINE_PATH = os.path.join(USER_DIR, 'src', 'zabbix_preprocessing_pipeline.pkl')
ARTIFACTS_PATH = os.path.join(MODEL_DIR, 'training_artifacts.json')


# ══════════════════════════════════════════════════════════════════
# MODEL DEFINITION (must match training)
# ══════════════════════════════════════════════════════════════════
class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, n_timesteps, encoder_units=None,
                 decoder_units=None, latent_dim=32, dropout_rate=0.2):
        super().__init__()
        encoder_units = encoder_units or [64, 32]
        decoder_units = decoder_units or [32, 64]
        self.n_features = n_features
        self.n_timesteps = n_timesteps

        self.encoder_lstm1 = nn.LSTM(n_features, encoder_units[0], batch_first=True, dropout=dropout_rate)
        self.encoder_lstm2 = nn.LSTM(encoder_units[0], encoder_units[1], batch_first=True)
        self.encoder_dropout = nn.Dropout(dropout_rate)
        self.bottleneck = nn.Linear(encoder_units[-1], latent_dim)
        self.bottleneck_act = nn.ReLU()

        self.decoder_lstm1 = nn.LSTM(latent_dim, decoder_units[0], batch_first=True, dropout=dropout_rate)
        self.decoder_lstm2 = nn.LSTM(decoder_units[0], decoder_units[1], batch_first=True)
        self.decoder_dropout = nn.Dropout(dropout_rate)
        self.output_layer = nn.Linear(decoder_units[-1], n_features)

    def encode(self, x):
        x, _ = self.encoder_lstm1(x)
        x, (h, _) = self.encoder_lstm2(x)
        h = self.encoder_dropout(h.squeeze(0))
        return self.bottleneck_act(self.bottleneck(h))

    def decode(self, z):
        x = z.unsqueeze(1).repeat(1, self.n_timesteps, 1)
        x, _ = self.decoder_lstm1(x)
        x, _ = self.decoder_lstm2(x)
        x = self.decoder_dropout(x)
        return self.output_layer(x)

    def forward(self, x):
        return self.decode(self.encode(x))


# ══════════════════════════════════════════════════════════════════
# SIMULATION
# ══════════════════════════════════════════════════════════════════
SCENARIOS = {
    'normal': {
        'system.cpu.util[,user]': (1, 15), 'system.cpu.util[,system]': (1, 5),
        'system.cpu.util[,iowait]': (0, 1), 'system.cpu.util[,idle]': (80, 97),
        'vm.memory.size[available]': (1.5e9, 2.5e9),
        'vfs.fs.size[/,pused]': (70, 76), 'vfs.fs.size[/,used]': (13e9, 15e9),
        'vfs.dev.read.rate[sda]': (0, 50), 'vfs.dev.write.rate[sda]': (0, 30),
        'net.if.in["ens33"]': (500, 5000), 'net.if.out["ens33"]': (200, 2000),
    },
    'cpu_spike': {
        'system.cpu.util[,user]': (85, 99), 'system.cpu.util[,system]': (0.5, 1.5),
        'system.cpu.util[,iowait]': (0, 0.5), 'system.cpu.util[,idle]': (0, 5),
        'vm.memory.size[available]': (0.5e9, 1e9),
        'vfs.fs.size[/,pused]': (70, 76), 'vfs.fs.size[/,used]': (13e9, 15e9),
        'vfs.dev.read.rate[sda]': (0, 10), 'vfs.dev.write.rate[sda]': (0, 5),
        'net.if.in["ens33"]': (500, 3000), 'net.if.out["ens33"]': (200, 1000),
    },
    'net_flood': {
        'system.cpu.util[,user]': (50, 80), 'system.cpu.util[,system]': (10, 30),
        'system.cpu.util[,iowait]': (0, 2), 'system.cpu.util[,idle]': (0, 15),
        'vm.memory.size[available]': (0.8e9, 1.5e9),
        'vfs.fs.size[/,pused]': (70, 76), 'vfs.fs.size[/,used]': (13e9, 15e9),
        'vfs.dev.read.rate[sda]': (0, 30), 'vfs.dev.write.rate[sda]': (0, 20),
        'net.if.in["ens33"]': (500_000, 2_000_000), 'net.if.out["ens33"]': (200_000, 800_000),
    },
    'disk_storm': {
        'system.cpu.util[,user]': (40, 70), 'system.cpu.util[,system]': (15, 35),
        'system.cpu.util[,iowait]': (10, 40), 'system.cpu.util[,idle]': (0, 10),
        'vm.memory.size[available]': (0.5e9, 1.2e9),
        'vfs.fs.size[/,pused]': (75, 90), 'vfs.fs.size[/,used]': (14e9, 17e9),
        'vfs.dev.read.rate[sda]': (500, 3000), 'vfs.dev.write.rate[sda]': (500, 3000),
        'net.if.in["ens33"]': (1000, 8000), 'net.if.out["ens33"]': (5000, 50000),
    },
}


def simulate_data(n_rows, scenario):
    now = datetime.now()
    timestamps = [now - timedelta(seconds=60 * (n_rows - i - 1)) for i in range(n_rows)]
    data = {'ts': timestamps}
    for key, rng in SCENARIOS[scenario].items():
        data[key] = np.random.uniform(rng[0], rng[1], n_rows)
    data['vm.memory.size[total]'] = np.full(n_rows, 8 * 1024**3)
    data['system.swap.size[,free]'] = data.get('system.swap.size[,free]', np.full(n_rows, 2 * 1024**3))
    data['system.swap.size[,total]'] = np.full(n_rows, 2 * 1024**3)
    return pd.DataFrame(data)


# ══════════════════════════════════════════════════════════════════
# PIPELINE FUNCTIONS
# ══════════════════════════════════════════════════════════════════
def preprocess(df_api, scaler, feature_cols, window_size):
    existing = {k: v for k, v in ZABBIX_COLUMN_MAP.items() if k in df_api.columns}
    df = df_api.rename(columns=existing)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    if all(c in df.columns for c in ['mem_total_bytes', 'mem_available_bytes']):
        df['mem_used_bytes'] = df['mem_total_bytes'] - df['mem_available_bytes']
        df['mem_used_pct'] = (df['mem_used_bytes'] / df['mem_total_bytes']) * 100
    if all(c in df.columns for c in ['swap_total_bytes', 'swap_free_bytes']):
        df['swap_used_bytes'] = df['swap_total_bytes'] - df['swap_free_bytes']
        df['swap_used_pct'] = np.where(df['swap_total_bytes'] > 0,
            (df['swap_used_bytes'] / df['swap_total_bytes']) * 100, 0)

    df[feature_cols] = df[feature_cols].ffill().bfill()
    scaled = scaler.transform(df[feature_cols].values)
    seqs = [scaled[i:i + window_size] for i in range(len(scaled) - window_size + 1)]
    return np.array(seqs), df


def predict(model, sequences, device, thresholds):
    model.eval()
    tensor = torch.FloatTensor(sequences).to(device)
    with torch.no_grad():
        recon = model(tensor)
        errors = ((tensor - recon) ** 2).mean(dim=(1, 2)).cpu().numpy()

    results = []
    for err in errors:
        if err > thresholds['disaster']:
            sev, code = 'Disaster', 3
        elif err > thresholds['high']:
            sev, code = 'High', 2
        elif err > thresholds['warning']:
            sev, code = 'Warning', 1
        else:
            sev, code = 'Normal', 0
        results.append({'anomaly_score': float(err), 'is_anomaly': code > 0,
                        'severity': sev, 'severity_code': code})
    return results


_last_alert = {}

def send_alert(prediction, source, config, dry_run):
    sev = prediction['severity']
    now = datetime.now()
    if sev in _last_alert:
        if (now - _last_alert[sev]).total_seconds() < config['cooldown_seconds']:
            return {'success': False, 'message': f'Cooldown active ({sev})'}
    _last_alert[sev] = now

    sev_info = SEVERITY_MAP.get(sev, SEVERITY_MAP['Normal'])
    details = json.dumps({
        'score': prediction['anomaly_score'], 'severity': sev,
        'action': sev_info['action'], 'source': source,
    })
    items = config['trapper_keys']
    send_data = [
        (items['anomaly_score'],  str(round(prediction['anomaly_score'], 6))),
        (items['severity'],       sev),
        (items['severity_code'],  str(prediction['severity_code'])),
        (items['details'],        details),
    ]
    return send_to_zabbix_batch(
        hostname=config['hostname'], send_data=send_data,
        server_ip=config['sender_ip'], port=config['sender_port'],
        dry_run=dry_run,
    )


# ══════════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description='ZabbixAIOps Middleware — Realtime Test')
    parser.add_argument('--interval', type=int, default=60, help='Seconds between runs (default: 60)')
    parser.add_argument('--max-iter', type=int, default=None, help='Stop after N iterations (default: infinite)')
    parser.add_argument('--live', action='store_true', help='Fetch from real Zabbix API instead of simulation')
    parser.add_argument('--send', action='store_true', help='Actually send to zabbix_sender (not dry run)')
    args = parser.parse_args()

    dry_run = not args.send
    scenario_cycle = list(SCENARIOS.keys())

    # ── Load model & pipeline ─────────────────────────────────────
    print("=" * 70)
    print("  ZabbixAIOps Middleware — Realtime Test")
    print("=" * 70)
    print(f"  Mode:      {'LIVE (Zabbix API)' if args.live else 'SIMULATED'}")
    print(f"  Sender:    {'REAL (zabbix_sender)' if args.send else 'DRY RUN'}")
    print(f"  Interval:  {args.interval}s")
    print(f"  Max iter:  {args.max_iter or '∞'}")
    print()

    # Artifacts
    with open(ARTIFACTS_PATH, 'r') as f:
        artifacts = json.load(f)
    hp = artifacts['hyperparameters']
    feature_cols = artifacts['feature_cols']
    thresholds = {
        'warning':  artifacts['threshold_p95'],
        'high':     artifacts['threshold_mean_3std'],
        'disaster': artifacts['threshold_p99'],
    }
    print(f"  Thresholds: warning={thresholds['warning']:.4f}  "
          f"high={thresholds['high']:.4f}  disaster={thresholds['disaster']:.4f}")

    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMAutoencoder(
        n_features=hp['n_features'], n_timesteps=hp['window_size'],
        encoder_units=hp['encoder_units'], decoder_units=hp['decoder_units'],
        latent_dim=hp['latent_dim'], dropout_rate=hp['dropout_rate'],
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print(f"  Model:     loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    # Pipeline scaler (PreprocessingConfig defined at module level for pickle)
    with open(PIPELINE_PATH, 'rb') as f:
        pipeline_data = pickle.load(f)
    scaler = pipeline_data['scaler']
    print(f"  Pipeline:  loaded (fitted={pipeline_data['is_fitted']})")

    # Zabbix API client (only if --live)
    zapi = None
    if args.live:
        try:
            zapi = ZabbixAPIClient(
                ZABBIX_CONFIG['server_url'],
                ZABBIX_CONFIG['api_user'],
                ZABBIX_CONFIG['api_password'],
            )
            zapi.login()
            print(f"  Zabbix:    connected to {ZABBIX_CONFIG['server_url']}")
        except Exception as e:
            print(f"  ⚠️  Zabbix API failed: {e}")
            print(f"       Falling back to simulation mode")
            args.live = False

    print(f"\n{'=' * 70}")
    print(f"  Starting loop — press Ctrl+C to stop")
    print(f"{'=' * 70}\n")

    iteration = 0
    try:
        while True:
            iteration += 1
            if args.max_iter and iteration > args.max_iter:
                break

            t_start = time.time()
            scenario = scenario_cycle[(iteration - 1) % len(scenario_cycle)]
            ts = datetime.now().strftime('%H:%M:%S')

            print(f"[{ts}] ── Iter {iteration} ", end="")

            # ── FETCH ─────────────────────────────────────────────
            if args.live and zapi:
                try:
                    df = zapi.fetch_latest_metrics(
                        ZABBIX_CONFIG['hostname'],
                        ZABBIX_MONITOR_ITEM_KEYS,
                        minutes=ZABBIX_CONFIG['fetch_minutes'],
                    )
                    source = 'zabbix_api'
                except Exception as e:
                    print(f"API error: {e} — using simulation")
                    df = simulate_data(hp['window_size'], scenario)
                    source = f'sim:{scenario}'
            else:
                df = simulate_data(hp['window_size'], scenario)
                source = f'sim:{scenario}'

            # ── PREPROCESS ────────────────────────────────────────
            seqs, _ = preprocess(df, scaler, feature_cols, hp['window_size'])

            # ── PREDICT ───────────────────────────────────────────
            preds = predict(model, seqs, device, thresholds)
            latest = preds[-1]

            # ── Color-coded severity output ───────────────────────
            sev = latest['severity']
            score = latest['anomaly_score']
            sev_colors = {'Normal': '32', 'Warning': '33', 'High': '31', 'Disaster': '35'}
            c = sev_colors.get(sev, '0')
            print(f"| {source:<20s} | score={score:>10.6f} | "
                  f"\033[{c}m{sev:<10s}\033[0m | ", end="")

            # ── SEND ──────────────────────────────────────────────
            if latest['is_anomaly']:
                result = send_alert(latest, source, ZABBIX_CONFIG, dry_run)
                print(f"→ {result['message']}")
            else:
                print(f"→ OK (no alert)")

            # ── WAIT ──────────────────────────────────────────────
            elapsed = time.time() - t_start
            wait = max(0, args.interval - elapsed)
            if args.max_iter and iteration >= args.max_iter:
                break
            if wait > 0:
                time.sleep(wait)

    except KeyboardInterrupt:
        print(f"\n\n⏹ Stopped after {iteration} iterations")
    finally:
        if zapi:
            zapi.logout()
            print("✅ Zabbix session closed")

    print(f"\n{'=' * 70}")
    print(f"  Done — {iteration} iterations completed")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
