import torch
import torch.nn as nn


class GatedAttentionModule(nn.Module):

    def __init__(self, d_model, nhead, fixed_size=24, dropout=0.5):
        super().__init__()
        self.fixed_size = fixed_size

        self.mha_t = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.mha_s = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.gate_t_generator = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Sigmoid()
        )
        self.gate_s_generator = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Sigmoid()
        )
        nn.init.constant_(self.gate_t_generator[0].bias, 1.0)
        nn.init.constant_(self.gate_s_generator[0].bias, 1.0)

    def forward(self, x):
        B, L, C = x.shape
        half_L = L // 2

        x_t = x[:, :half_L, :]
        x_s = x[:, half_L:, :]

        attn_t, _ = self.mha_t(query=x_t, key=x_t, value=x_t)
        attn_s, _ = self.mha_s(query=x_s, key=x_s, value=x_s)

        attn_t_transpose = attn_t.transpose(1, 2)
        attn_s_transpose = attn_s.transpose(1, 2)

        gate_t = self.gate_t_generator(attn_t_transpose)
        gate_s = self.gate_s_generator(attn_s_transpose)

        self.last_gate = gate_t.detach()

        attn_t_gated = attn_t_transpose * gate_t
        attn_s_gated = attn_s_transpose * gate_s

        attn_out_fused = torch.cat([attn_t_gated, attn_s_gated], dim=2).transpose(1, 2)
        return attn_out_fused
