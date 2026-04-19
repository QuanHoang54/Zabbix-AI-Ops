#!/usr/bin/env python3
"""
Train LSTM Autoencoder v2 — 17 features, two-phase training.

Phase 1: Pretrain on synthetic normal data (large volume, diverse patterns)
Phase 2: Finetune on real Zabbix CSV data (real correlations, real noise)

Usage:
    python train_lstm_v2.py
    python train_lstm_v2.py --phase1-only
    python train_lstm_v2.py --phase2-only --checkpoint models/finetuned_v2/lstm_phase1.pt

Output:
    models/finetuned_v2/
        lstm_phase1.pt          — after synthetic pretrain
        lstm_autoencoder_v2.pt  — final model after real finetune
        training_artifacts_v2.json
        preprocessing_pipeline_v2.pkl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Project imports ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'Users' / 'tonydinh' / 'src'))

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import (
    ZabbixPreprocessingPipeline,
    PreprocessingConfig,
    DEFAULT_FEATURE_COLS,
)
from utils.attack_dataset_seed import generate_attack_dataset, FEATURE_COLS

# ── Constants ────────────────────────────────────────────────────────
N_FEATURES = len(DEFAULT_FEATURE_COLS)  # 17
WINDOW_SIZE = 10
LATENT_DIM = 32
ENCODER_UNITS = [64, 32]
DECODER_UNITS = [32, 64]
DROPOUT = 0.2

MODEL_DIR = PROJECT_ROOT / 'models' / 'finetuned_v2'
DATA_DIR = PROJECT_ROOT / 'Users' / 'tonydinh' / 'src' / 'data'

# Phase 1 config
P1_SAMPLES = 3000        # synthetic normal windows
P1_EPOCHS = 80
P1_LR = 1e-3
P1_BATCH = 64
P1_PATIENCE = 12

# Phase 2 config
P2_EPOCHS = 60
P2_LR = 3e-4
P2_BATCH = 64
P2_PATIENCE = 10

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════════════════
# Phase 1: Synthetic Pretrain
# ═══════════════════════════════════════════════════════════════════════

def generate_synthetic_normal(n_windows: int, seed: int = 42) -> np.ndarray:
    """Generate synthetic normal data using the attack seeder's normal profile."""
    ds = generate_attack_dataset(
        samples_per_class=n_windows,
        intensities=['moderate'],
        window_size=WINDOW_SIZE,
        seed=seed,
        attack_types=['normal'],
    )
    return ds['X']  # shape (n_windows, 10, 17)


def train_phase1(model, save_dir: Path, seed: int = 42):
    """Phase 1: pretrain on synthetic normal data."""
    print("\n" + "=" * 65)
    print("  Phase 1: Synthetic Pretrain")
    print("=" * 65)

    # Generate synthetic data
    print(f"\n  Generating {P1_SAMPLES} synthetic normal windows...")
    X_synth = generate_synthetic_normal(P1_SAMPLES, seed=seed)
    print(f"  Shape: {X_synth.shape}")

    # Fit scaler on synthetic data for normalization
    X_flat = X_synth.reshape(-1, N_FEATURES)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_flat_sc = scaler.fit_transform(X_flat)
    X_sc = X_flat_sc.reshape(X_synth.shape)

    # Split 85/15
    n_train = int(len(X_sc) * 0.85)
    X_train = X_sc[:n_train]
    X_val = X_sc[n_train:]
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}")

    train_ds = TensorDataset(torch.FloatTensor(X_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val))
    train_dl = DataLoader(train_ds, batch_size=P1_BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=P1_BATCH)

    optimizer = torch.optim.Adam(model.parameters(), lr=P1_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, min_lr=1e-6
    )
    criterion = nn.MSELoss()

    best_val = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': []}

    print(f"\n  Training for up to {P1_EPOCHS} epochs (patience={P1_PATIENCE})...")
    print(f"  {'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>12}  {'LR':>10}  {'Status'}")
    print("  " + "-" * 60)

    for epoch in range(P1_EPOCHS):
        # Train
        model.train()
        train_losses = []
        for (batch,) in train_dl:
            batch = batch.to(DEVICE)
            recon = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for (batch,) in val_dl:
                batch = batch.to(DEVICE)
                recon = model(batch)
                val_losses.append(criterion(recon, batch).item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        scheduler.step(val_loss)

        status = ""
        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_dir / 'lstm_phase1.pt')
            status = "* best"
        else:
            patience_counter += 1

        lr = optimizer.param_groups[0]['lr']
        if epoch % 5 == 0 or status or patience_counter >= P1_PATIENCE:
            print(f"  {epoch+1:>6}  {train_loss:>12.6f}  {val_loss:>12.6f}  {lr:>10.2e}  {status}")

        if patience_counter >= P1_PATIENCE:
            print(f"\n  Early stop at epoch {epoch+1}")
            break

    # Reload best
    model.load_state_dict(torch.load(save_dir / 'lstm_phase1.pt', weights_only=True))
    print(f"\n  Phase 1 complete — best val loss: {best_val:.6f}")
    return history


# ═══════════════════════════════════════════════════════════════════════
# Phase 2: Real Data Finetune
# ═══════════════════════════════════════════════════════════════════════

def load_real_data() -> np.ndarray:
    """Load all real Zabbix CSVs and create training sequences."""
    import pandas as pd

    csv_files = sorted(DATA_DIR.glob('zabbix_*.csv'))
    # Exclude wide-format files
    csv_files = [f for f in csv_files if 'wide' not in f.name]

    print(f"\n  Loading {len(csv_files)} real CSV files...")

    config = PreprocessingConfig(
        feature_cols=list(DEFAULT_FEATURE_COLS),
        window_size=WINDOW_SIZE,
    )
    pipeline = ZabbixPreprocessingPipeline(config)

    all_dfs = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        df = pipeline.standardize_columns(df)
        df = pipeline.derive_features(df)
        df = pipeline.handle_missing(df)
        all_dfs.append(df)
        print(f"    {csv_path.name}: {len(df):,} rows")

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"  Combined: {len(combined):,} rows")

    # Fit scaler on all real data
    pipeline.fit(combined, verbose=False)

    # Save pipeline for inference
    pipeline.save(MODEL_DIR / 'preprocessing_pipeline_v2.pkl')

    # Transform and create sequences
    scaled = pipeline.transform(combined)
    sequences = pipeline.create_sequences(scaled)
    print(f"  Sequences: {sequences.shape}")

    return sequences, pipeline


def train_phase2(model, save_dir: Path):
    """Phase 2: finetune on real Zabbix data."""
    print("\n" + "=" * 65)
    print("  Phase 2: Real Data Finetune")
    print("=" * 65)

    X_real, pipeline = load_real_data()

    # Temporal split 85/15
    n_train = int(len(X_real) * 0.85)
    X_train = X_real[:n_train]
    X_val = X_real[n_train:]
    print(f"  Train: {len(X_train):,}, Val: {len(X_val):,}")

    train_ds = TensorDataset(torch.FloatTensor(X_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val))
    train_dl = DataLoader(train_ds, batch_size=P2_BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=P2_BATCH)

    optimizer = torch.optim.Adam(model.parameters(), lr=P2_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=4, factor=0.5, min_lr=1e-6
    )
    criterion = nn.MSELoss()

    best_val = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': []}

    print(f"\n  Training for up to {P2_EPOCHS} epochs (patience={P2_PATIENCE})...")
    print(f"  {'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>12}  {'LR':>10}  {'Status'}")
    print("  " + "-" * 60)

    for epoch in range(P2_EPOCHS):
        model.train()
        train_losses = []
        for (batch,) in train_dl:
            batch = batch.to(DEVICE)
            recon = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for (batch,) in val_dl:
                batch = batch.to(DEVICE)
                recon = model(batch)
                val_losses.append(criterion(recon, batch).item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        scheduler.step(val_loss)

        status = ""
        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_dir / 'lstm_autoencoder_v2.pt')
            status = "* best"
        else:
            patience_counter += 1

        lr = optimizer.param_groups[0]['lr']
        if epoch % 5 == 0 or status or patience_counter >= P2_PATIENCE:
            print(f"  {epoch+1:>6}  {train_loss:>12.6f}  {val_loss:>12.6f}  {lr:>10.2e}  {status}")

        if patience_counter >= P2_PATIENCE:
            print(f"\n  Early stop at epoch {epoch+1}")
            break

    model.load_state_dict(torch.load(save_dir / 'lstm_autoencoder_v2.pt', weights_only=True))
    print(f"\n  Phase 2 complete — best val loss: {best_val:.6f}")
    return history


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Train LSTM Autoencoder v2 (17 features)")
    parser.add_argument('--phase1-only', action='store_true', help="Only run Phase 1")
    parser.add_argument('--phase2-only', action='store_true', help="Only run Phase 2")
    parser.add_argument('--checkpoint', type=str, help="Load checkpoint for Phase 2")
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  LSTM Autoencoder v2 Training Pipeline")
    print("=" * 65)
    print(f"  Features: {N_FEATURES}")
    print(f"  Window:   {WINDOW_SIZE}")
    print(f"  Latent:   {LATENT_DIM}")
    print(f"  Device:   {DEVICE}")
    print(f"  Output:   {MODEL_DIR}")

    # Build model
    model = LSTMAutoencoder(
        n_features=N_FEATURES,
        n_timesteps=WINDOW_SIZE,
        encoder_units=ENCODER_UNITS,
        decoder_units=DECODER_UNITS,
        latent_dim=LATENT_DIM,
        dropout_rate=DROPOUT,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Params:   {total_params:,}")

    start = time.time()
    history = {'phase1': None, 'phase2': None}

    if args.checkpoint:
        print(f"\n  Loading checkpoint: {args.checkpoint}")
        model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=DEVICE))

    if not args.phase2_only:
        history['phase1'] = train_phase1(model, MODEL_DIR, seed=args.seed)

    if not args.phase1_only:
        if not args.checkpoint and not args.phase2_only:
            pass  # model already has phase1 weights
        history['phase2'] = train_phase2(model, MODEL_DIR)

    elapsed = time.time() - start

    # Save artifacts
    artifacts = {
        'n_features': N_FEATURES,
        'window_size': WINDOW_SIZE,
        'latent_dim': LATENT_DIM,
        'encoder_units': ENCODER_UNITS,
        'decoder_units': DECODER_UNITS,
        'dropout': DROPOUT,
        'feature_cols': list(DEFAULT_FEATURE_COLS),
        'training_time_sec': round(elapsed, 1),
        'device': str(DEVICE),
        'phase1_epochs': len(history['phase1']['train_loss']) if history['phase1'] else 0,
        'phase2_epochs': len(history['phase2']['train_loss']) if history['phase2'] else 0,
        'phase1_best_val': min(history['phase1']['val_loss']) if history['phase1'] else None,
        'phase2_best_val': min(history['phase2']['val_loss']) if history['phase2'] else None,
    }
    with open(MODEL_DIR / 'training_artifacts_v2.json', 'w') as f:
        json.dump(artifacts, f, indent=2)

    print(f"\n{'=' * 65}")
    print(f"  Training complete in {elapsed:.1f}s")
    print(f"  Phase 1 best val: {artifacts['phase1_best_val']}")
    print(f"  Phase 2 best val: {artifacts['phase2_best_val']}")
    print(f"  Saved to: {MODEL_DIR}")
    print(f"{'=' * 65}")


if __name__ == '__main__':
    main()
