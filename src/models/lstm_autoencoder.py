"""
LSTM Autoencoder for time-series anomaly detection.

Single source of truth — used by both training notebooks and middleware.

Architecture:
    Encoder: Stacked LSTM → compressed latent vector
    Decoder: Latent → repeat → Stacked LSTM → Linear reconstruction
"""

import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """
    LSTM Autoencoder for time-series anomaly detection.

    Input:  (batch, n_timesteps, n_features)
    Output: (batch, n_timesteps, n_features)  — reconstructed input
    """

    def __init__(
        self,
        n_features: int,
        n_timesteps: int,
        encoder_units: list = None,
        decoder_units: list = None,
        latent_dim: int = 32,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        encoder_units = encoder_units or [64, 32]
        decoder_units = decoder_units or [32, 64]

        self.n_features = n_features
        self.n_timesteps = n_timesteps
        self.latent_dim = latent_dim

        # ── Encoder ─────────────────────────────────────────────────
        self.encoder_lstm1 = nn.LSTM(
            input_size=n_features,
            hidden_size=encoder_units[0],
            batch_first=True,
        )
        self.encoder_lstm2 = nn.LSTM(
            input_size=encoder_units[0],
            hidden_size=encoder_units[1],
            batch_first=True,
        )
        self.encoder_dropout = nn.Dropout(dropout_rate)

        # ── Bottleneck ──────────────────────────────────────────────
        self.bottleneck = nn.Linear(encoder_units[-1], latent_dim)
        self.bottleneck_act = nn.ReLU()

        # ── Decoder ─────────────────────────────────────────────────
        self.decoder_lstm1 = nn.LSTM(
            input_size=latent_dim,
            hidden_size=decoder_units[0],
            batch_first=True,
        )
        self.decoder_lstm2 = nn.LSTM(
            input_size=decoder_units[0],
            hidden_size=decoder_units[1],
            batch_first=True,
        )
        self.decoder_dropout = nn.Dropout(dropout_rate)

        # ── Output ──────────────────────────────────────────────────
        self.output_layer = nn.Linear(decoder_units[-1], n_features)

    def encode(self, x):
        """Encode input sequence to latent representation."""
        x, _ = self.encoder_lstm1(x)
        x, (h, _) = self.encoder_lstm2(x)
        h = self.encoder_dropout(h.squeeze(0))
        z = self.bottleneck_act(self.bottleneck(h))
        return z

    def decode(self, z):
        """Decode latent representation back to sequence."""
        x = z.unsqueeze(1).repeat(1, self.n_timesteps, 1)
        x, _ = self.decoder_lstm1(x)
        x, _ = self.decoder_lstm2(x)
        x = self.decoder_dropout(x)
        x = self.output_layer(x)
        return x

    def forward(self, x):
        z = self.encode(x)
        reconstruction = self.decode(z)
        return reconstruction
