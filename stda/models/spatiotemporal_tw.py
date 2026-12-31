import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatiotemporalTwoStreamModule(nn.Module):

    def __init__(self, n_channels, emb_size=40, n_samples=384, target_len=48):
        super().__init__()
        self.conv1_t = nn.Conv2d(1, emb_size, (1, 9), padding=(0, 4), bias=False)
        self.bn1_t = nn.BatchNorm2d(emb_size)
        self.conv_spatial_t = nn.Conv2d(emb_size, emb_size, (n_channels, 1), bias=False)
        self.bn_spatial_t = nn.BatchNorm2d(emb_size)

        self.conv2_t = nn.Conv1d(emb_size, emb_size, kernel_size=5, padding=2, bias=False)
        self.bn2_t = nn.BatchNorm1d(emb_size)

        self.conv3_t = nn.Conv1d(emb_size, emb_size, kernel_size=3, padding=1, bias=False)
        self.bn3_t = nn.BatchNorm1d(emb_size)

        self.conv1_s = nn.Conv2d(1, emb_size, (n_channels, 1), bias=False)
        self.bn1_s = nn.BatchNorm2d(emb_size)

        self.conv2_s = nn.Conv1d(emb_size, emb_size, kernel_size=5, padding=2, bias=False)
        self.bn2_s = nn.BatchNorm1d(emb_size)

        self.conv3_s = nn.Conv1d(emb_size, emb_size, kernel_size=3, padding=1, bias=False)
        self.bn3_s = nn.BatchNorm1d(emb_size)

        self.pool = nn.AvgPool1d(2)
        self.final_pool = nn.AdaptiveAvgPool1d(target_len)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        x_t = self.conv1_t(x)
        x_t = F.elu(self.bn1_t(x_t))

        x_t = self.conv_spatial_t(x_t)
        x_t = F.elu(self.bn_spatial_t(x_t)).squeeze(2)

        x_t = self.pool(x_t)
        x_t = self.pool(F.elu(self.bn2_t(self.conv2_t(x_t))))
        x_t = self.drop(self.final_pool(F.elu(self.bn3_t(self.conv3_t(x_t)))))

        time_tokens = x_t.permute(0, 2, 1)

        x_s = self.conv1_s(x)
        x_s = F.elu(self.bn1_s(x_s)).squeeze(2)
        x_s = self.pool(x_s)
        x_s = self.pool(F.elu(self.bn2_s(self.conv2_s(x_s))))
        x_s = self.drop(self.final_pool(F.elu(self.bn3_s(self.conv3_s(x_s)))))
        spatial_tokens = x_s.permute(0, 2, 1)

        self.last_time_tokens = time_tokens.detach()
        self.last_spatial_tokens = spatial_tokens.detach()

        fused_tokens = torch.cat([time_tokens, spatial_tokens], dim=1)
        return fused_tokens
