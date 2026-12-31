import torch
import torch.nn as nn

from .gate_att import GatedAttentionModule
from .mffn import MFFN


class STDABlock(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=160, fixed_size=24, dropout=0.5):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.dwconv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)

        self.norm_attn = nn.LayerNorm(d_model)
        self.gate_att = GatedAttentionModule(d_model, nhead, fixed_size, dropout)
        self.layer_scale_1 = nn.Parameter(torch.ones(d_model) * 0.1)

        self.mffn = MFFN(d_model, dim_feedforward=dim_feedforward, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        res1 = x
        x_norm = self.norm1(x)
        x_conv = self.dwconv1(x_norm.transpose(1, 2)).transpose(1, 2)
        x_1 = res1 + x_conv

        res2 = x_1
        x_att = self.gate_att(self.norm_attn(x_1))
        x_2 = res2 + self.drop(self.layer_scale_1 * x_att)

        return x_2 + self.mffn(x_2)
