"""Temporal depthwise CNN + bidirectional GRU + CTC for emg2qwerty.

This module reuses the existing GRUCTCModule for preprocessing, CTC loss,
character decoding, CER metrics, optimizer, and training/validation/testing.
Only the temporal encoder is changed; the original GRU and TDS files remain
untouched.
"""

from collections.abc import Sequence

import torch
from omegaconf import DictConfig
from torch import nn

from emg2qwerty.gru_lightning import GRUCTCModule, GRUEncoder


class TemporalDepthwiseConv1D(nn.Module):
    """Extract local temporal patterns without changing sequence length.

    Input and output: (time, batch, features). A depthwise convolution
    independently filters each feature across neighboring time steps.
    Residual connection and LayerNorm help preserve input information.
    """

    def __init__(
        self,
        num_features: int,
        kernel_size: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be a positive odd integer")

        self.conv = nn.Conv1d(
            in_channels=num_features,
            out_channels=num_features,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=num_features,  # depthwise convolution: very few extra weights
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, F) -> Conv1d format (N, F, T)
        features = inputs.permute(1, 2, 0)
        features = self.conv(features)
        features = features.permute(2, 0, 1)  # (T, N, F)
        features = self.dropout(self.activation(features))
        return self.layer_norm(inputs + features)


class CNNGRUCTCModule(GRUCTCModule):
    """Reuse GRU training/CTC logic with a temporal CNN before the GRU."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int,
        num_layers: int,
        dropout: float,
        conv_kernel_size: int,
        conv_dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__(
            in_features=in_features,
            mlp_features=mlp_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            decoder=decoder,
        )

        num_features = self.NUM_BANDS * mlp_features[-1]  # 2 * 384 = 768
        # Original model index 3 is GRUEncoder. Replace only that encoder.
        self.model[3] = nn.Sequential(
            TemporalDepthwiseConv1D(
                num_features=num_features,
                kernel_size=conv_kernel_size,
                dropout=conv_dropout,
            ),
            GRUEncoder(
                input_size=num_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            ),
        )

        # Ensure the CNN-specific settings are stored and restored in .ckpt.
        self.save_hyperparameters(
            {"conv_kernel_size": conv_kernel_size, "conv_dropout": conv_dropout}
        )
