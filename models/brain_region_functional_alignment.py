# -*- coding: utf-8 -*-
"""Brain-region functional alignment encoder: multi-subject CNN + projection head.

The encoder maps every SEEG contact's 10-s segment to a 32-d functional
embedding. It is pre-trained with supervised contrastive loss across subjects
and then frozen (or fine-tuned) for the seizure detection classifier.
"""
import torch.nn as nn
import torch.nn.functional as F


class ContactFunctionalEncoder(nn.Module):
    """1-D CNN over a single contact segment (1 channel, 5000 samples @ 500 Hz)."""

    def __init__(self, embedding_dim=32, dropout=0.3, normalized_output=True,
                 in_channels=1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Conv1d(in_channels, 64, kernel_size=15, stride=4),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.MaxPool1d(3, stride=2), nn.Dropout(dropout),

            nn.Conv1d(64, 128, kernel_size=11, stride=2),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.MaxPool1d(3, stride=2), nn.Dropout(dropout),

            nn.Conv1d(128, 128, kernel_size=11, stride=2),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.MaxPool1d(3, stride=2), nn.Dropout(dropout),

            nn.Conv1d(128, 128, kernel_size=7, stride=2),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(dropout),

            nn.Conv1d(128, 128, kernel_size=5, stride=2),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(10),
        ])
        self.fc = nn.Sequential(
            nn.Linear(10 * 128, embedding_dim),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.normalized_output = normalized_output

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.fc(x.view(x.size(0), -1))
        return F.normalize(x, p=2, dim=1) if self.normalized_output else x

    embed = forward


class SupConNetMultiSubject(nn.Module):
    """Encoder + projection head used during contrastive pre-training."""

    def __init__(self, embedding_dim=32, proj_dim=32, dropout=0.1,
                 normalized_output=True, in_channels=1):
        super().__init__()
        self.encoder = ContactFunctionalEncoder(embedding_dim, dropout,
                                                normalized_output, in_channels)
        self.proj = nn.Sequential(
            nn.Linear(embedding_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x):
        """x: (B, 1, T) -> h: (B, embedding_dim), normalized by default.

        This is encoder.embed(x), not the projected contrastive representation.
        """
        return self.encoder.embed(x)

    def project(self, x):
        return F.normalize(self.proj(self.forward(x)), p=2, dim=1)
