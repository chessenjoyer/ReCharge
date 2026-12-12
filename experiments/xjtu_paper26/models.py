"""Adapt published temporal networks to the shared charge descriptors."""
import torch
from torch import nn

from soh.peng.charge_attention import ChargeAttentionNet


class MultiHeadSE(nn.Module):
    """Zhang et al., Eqs. 18–21. Independent excitation heads share a pooled descriptor."""

    def __init__(self, width=128, heads=4, hidden=12):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, width), nn.Sigmoid())
            for _ in range(heads)
        ])

    def forward(self, sequence):
        summary = sequence.mean(dim=1)
        gate = torch.stack([head(summary) for head in self.heads]).mean(dim=0)
        return sequence * gate.unsqueeze(1)


class SEConvLSTM(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(features, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 48, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2)
        )
        self.lstm = nn.LSTM(48, 128, num_layers=2, dropout=0.1, batch_first=True)
        self.se = MultiHeadSE()
        self.head = nn.Linear(128, 1)

    def forward(self, window):
        x = self.conv(window.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(x)
        return self.head(self.se(h)[:, -1]).squeeze(-1)


MODELS = {
    "liang": lambda n: ChargeAttentionNet(n, use_cbam=True),
    "plain": lambda n: ChargeAttentionNet(n, use_cbam=False),
    "zhang": SEConvLSTM,
}
