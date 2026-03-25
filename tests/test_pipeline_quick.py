#!/usr/bin/env python3
"""Quick one-shot test — run pipeline once per scenario, no loop, no sleep."""
import sys, os, json, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'Users', 'tonydinh', 'src'))

from utils.common_utils import ZABBIX_COLUMN_MAP
from utils.zabbix_api import send_to_zabbix_batch


class PreprocessingConfig:
    def __init__(self, feature_cols, window_size):
        self.feature_cols = feature_cols
        self.window_size = window_size


class LSTMAutoencoder(nn.Module):
    def __init__(self, nf, nt, eu=None, du=None, ld=32, dr=0.2):
        super().__init__()
        eu = eu or [64, 32]; du = du or [32, 64]
        self.n_features = nf; self.n_timesteps = nt
        self.encoder_lstm1 = nn.LSTM(nf, eu[0], batch_first=True, dropout=dr)
        self.encoder_lstm2 = nn.LSTM(eu[0], eu[1], batch_first=True)
        self.encoder_dropout = nn.Dropout(dr)
        self.bottleneck = nn.Linear(eu[-1], ld)
        self.bottleneck_act = nn.ReLU()
        self.decoder_lstm1 = nn.LSTM(ld, du[0], batch_first=True, dropout=dr)
        self.decoder_lstm2 = nn.LSTM(du[0], du[1], batch_first=True)
        self.decoder_dropout = nn.Dropout(dr)
        self.output_layer = nn.Linear(du[-1], nf)

    def forward(self, x):
        x, _ = self.encoder_lstm1(x)
        x, (h, _) = self.encoder_lstm2(x)
        h = self.encoder_dropout(h.squeeze(0))
        z = self.bottleneck_act(self.bottleneck(h))
        x = z.unsqueeze(1).repeat(1, self.n_timesteps, 1)
        x, _ = self.decoder_lstm1(x)
        x, _ = self.decoder_lstm2(x)
        x = self.decoder_dropout(x)
        return self.output_layer(x)


def simulate(n, scenario):
    SCENARIOS = {
        'normal':     {'system.cpu.util[,user]':(1,15),'system.cpu.util[,system]':(1,5),'system.cpu.util[,iowait]':(0,1),'system.cpu.util[,idle]':(80,97),'vm.memory.size[available]':(1.5e9,2.5e9),'vfs.fs.size[/,pused]':(70,76),'vfs.fs.size[/,used]':(13e9,15e9),'vfs.dev.read.rate[sda]':(0,50),'vfs.dev.write.rate[sda]':(0,30),'net.if.in["ens33"]':(500,5000),'net.if.out["ens33"]':(200,2000)},
        'cpu_spike':  {'system.cpu.util[,user]':(85,99),'system.cpu.util[,system]':(0.5,1.5),'system.cpu.util[,iowait]':(0,0.5),'system.cpu.util[,idle]':(0,5),'vm.memory.size[available]':(0.5e9,1e9),'vfs.fs.size[/,pused]':(70,76),'vfs.fs.size[/,used]':(13e9,15e9),'vfs.dev.read.rate[sda]':(0,10),'vfs.dev.write.rate[sda]':(0,5),'net.if.in["ens33"]':(500,3000),'net.if.out["ens33"]':(200,1000)},
        'net_flood':  {'system.cpu.util[,user]':(50,80),'system.cpu.util[,system]':(10,30),'system.cpu.util[,iowait]':(0,2),'system.cpu.util[,idle]':(0,15),'vm.memory.size[available]':(0.8e9,1.5e9),'vfs.fs.size[/,pused]':(70,76),'vfs.fs.size[/,used]':(13e9,15e9),'vfs.dev.read.rate[sda]':(0,30),'vfs.dev.write.rate[sda]':(0,20),'net.if.in["ens33"]':(500000,2000000),'net.if.out["ens33"]':(200000,800000)},
        'disk_storm': {'system.cpu.util[,user]':(40,70),'system.cpu.util[,system]':(15,35),'system.cpu.util[,iowait]':(10,40),'system.cpu.util[,idle]':(0,10),'vm.memory.size[available]':(0.5e9,1.2e9),'vfs.fs.size[/,pused]':(75,90),'vfs.fs.size[/,used]':(14e9,17e9),'vfs.dev.read.rate[sda]':(500,3000),'vfs.dev.write.rate[sda]':(500,3000),'net.if.in["ens33"]':(1000,8000),'net.if.out["ens33"]':(5000,50000)},
    }
    now = datetime.now()
    data = {'ts': [now - timedelta(seconds=60*(n-i-1)) for i in range(n)]}
    for k, rng in SCENARIOS[scenario].items():
        data[k] = np.random.uniform(rng[0], rng[1], n)
    data['vm.memory.size[total]'] = np.full(n, 8*1024**3)
    data['system.swap.size[,free]'] = np.full(n, 2*1024**3)
    data['system.swap.size[,total]'] = np.full(n, 2*1024**3)
    return pd.DataFrame(data)


def preprocess(df, scaler, feature_cols, window_size):
    ex = {k: v for k, v in ZABBIX_COLUMN_MAP.items() if k in df.columns}
    df2 = df.rename(columns=ex)
    df2['timestamp'] = pd.to_datetime(df2['timestamp'])
    df2 = df2.sort_values('timestamp').reset_index(drop=True)
    if all(c in df2.columns for c in ['mem_total_bytes', 'mem_available_bytes']):
        df2['mem_used_bytes'] = df2['mem_total_bytes'] - df2['mem_available_bytes']
        df2['mem_used_pct'] = (df2['mem_used_bytes'] / df2['mem_total_bytes']) * 100
    if all(c in df2.columns for c in ['swap_total_bytes', 'swap_free_bytes']):
        df2['swap_used_bytes'] = df2['swap_total_bytes'] - df2['swap_free_bytes']
        df2['swap_used_pct'] = np.where(df2['swap_total_bytes'] > 0,
            (df2['swap_used_bytes'] / df2['swap_total_bytes']) * 100, 0)
    df2[feature_cols] = df2[feature_cols].ffill().bfill()
    scaled = scaler.transform(df2[feature_cols].values)
    seqs = [scaled[i:i+window_size] for i in range(len(scaled) - window_size + 1)]
    return np.array(seqs)


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Load artifacts
    with open(os.path.join(base, 'Users/tonydinh/models/training_artifacts.json')) as f:
        art = json.load(f)
    hp = art['hyperparameters']
    feature_cols = art['feature_cols']
    thresholds = {
        'warning': art['threshold_p95'],
        'high': art['threshold_mean_3std'],
        'disaster': art['threshold_p99'],
    }

    # Load scaler
    with open(os.path.join(base, 'Users/tonydinh/src/zabbix_preprocessing_pipeline.pkl'), 'rb') as f:
        scaler = pickle.load(f)['scaler']

    # Load model
    model = LSTMAutoencoder(hp['n_features'], hp['window_size'],
                            hp['encoder_units'], hp['decoder_units'],
                            hp['latent_dim'], hp['dropout_rate'])
    model.load_state_dict(torch.load(
        os.path.join(base, 'Users/tonydinh/models/lstm_autoencoder_best.pt'),
        map_location='cpu', weights_only=True))
    model.eval()

    print("=" * 70)
    print("  Pipeline Quick Test — all 4 scenarios (no Zabbix required)")
    print("=" * 70)
    print(f"  Thresholds: W={thresholds['warning']:.4f}  "
          f"H={thresholds['high']:.4f}  D={thresholds['disaster']:.4f}")
    print(f"  Model: {sum(p.numel() for p in model.parameters()):,} params")
    print()
    print(f"  {'Scenario':<12} {'Score':>12} {'Severity':<10} {'Anomaly':>8}  {'Sender Result'}")
    print("  " + "-" * 62)

    errors = 0
    for scenario in ['normal', 'cpu_spike', 'net_flood', 'disk_storm']:
        try:
            # Simulate → preprocess → predict → send (dry run)
            df = simulate(hp['window_size'], scenario)
            seqs = preprocess(df, scaler, feature_cols, hp['window_size'])
            tensor = torch.FloatTensor(seqs)
            with torch.no_grad():
                recon = model(tensor)
                errs = ((tensor - recon)**2).mean(dim=(1, 2)).numpy()
            score = float(errs[-1])

            if score > thresholds['disaster']:     sev, code = 'Disaster', 3
            elif score > thresholds['high']:       sev, code = 'High', 2
            elif score > thresholds['warning']:    sev, code = 'Warning', 1
            else:                                  sev, code = 'Normal', 0

            sr = send_to_zabbix_batch(
                'Ubuntu-quannh',
                [('ai.anomaly.score', str(round(score, 6))),
                 ('ai.anomaly.severity', sev),
                 ('ai.anomaly.severity_code', str(code))],
                '192.168.8.147', 10051, dry_run=True,
            )
            print(f"  {scenario:<12} {score:>12.4f} {sev:<10} {str(code > 0):>8}  {sr['message']}")
        except Exception as ex:
            print(f"  {scenario:<12} ERROR: {type(ex).__name__}: {ex}")
            errors += 1

    print()
    print("=" * 70)
    if errors == 0:
        print("  ✅ All 4 scenarios passed — no errors")
    else:
        print(f"  ⚠️  {errors} scenario(s) failed")
    print("=" * 70)
    return errors


if __name__ == '__main__':
    sys.exit(main())
