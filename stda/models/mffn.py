import torch
import torch.nn as nn
import torch.nn.functional as F


class MFFN(nn.Module):

    def __init__(self, d_model, dim_feedforward=160, dropout=0.5):
        super().__init__()
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.dwconv2 = nn.Conv1d(dim_feedforward, dim_feedforward, kernel_size=3, padding=1, groups=dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        self.drop = nn.Dropout(dropout)
        self.layer_scale = nn.Parameter(torch.ones(d_model) * 0.1)

    def forward(self, x):
        h = self.norm2(x)
        h = F.gelu(self.fc1(h))
        h = self.dwconv2(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.fc2(h))
        return self.layer_scale * h
