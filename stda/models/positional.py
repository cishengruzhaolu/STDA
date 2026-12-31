import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):

    def __init__(self, seq_len, d_model):
        super().__init__()
        self.positions = nn.Parameter(torch.randn(seq_len, d_model))

    def forward(self, x):
        return x + self.positions
