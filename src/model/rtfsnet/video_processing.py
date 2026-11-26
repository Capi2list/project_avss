import math

import torch
from torch import nn


class ConvBlock1D(nn.Module):
    def __init__(self, channels, kernel_size, stride, groups):
        super().__init__()
        self.pad = nn.ConstantPad1d(((kernel_size - 1) // 2, kernel_size // 2), 0)
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
        )
        self.prelu = nn.PReLU()
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x):
        x = self.pad(x)
        x = self.conv(x)
        x = self.prelu(x)
        x = self.norm(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, channels, max_len=5000):
        super().__init__()
        self.channels = channels
        pe = torch.zeros(max_len, channels)
        positions = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, channels, 2, dtype=torch.float32)
            * (-math.log(10000.0) / channels)
        )
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term[: pe[:, 1::2].shape[1]])
        pe = pe.transpose(0, 1).unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        T = x.size(2)
        x = x + self.pe[:, :, :T]
        return x


class VPTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=4,
        ffn_a=4,
        dropout=0.1,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.norm1 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)
        self.pos_enc = PositionalEncoding(dim)
        self.mhsa = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.GroupNorm(1, dim)
        self.net = nn.Sequential(
            *[
                nn.Conv1d(dim, dim * ffn_a, kernel_size=1),
                nn.GELU(),
                nn.Conv1d(
                    dim * ffn_a,
                    dim * ffn_a,
                    kernel_size=3,
                    padding=1,
                    groups=dim * ffn_a,
                ),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(dim * ffn_a, dim, kernel_size=1),
                nn.Dropout(dropout),
            ]
        )

    def forward(self, x):
        x = self.pos_enc(x).transpose(1, 2).contiguous()  # [B, T, C]
        residual = x
        y = self.norm1(x)
        y, _ = self.mhsa(y, y, y, need_weights=False)
        x = residual + self.dropout1(y)
        residual = x
        y = self.norm2(x.transpose(1, 2).contiguous())  # [B, C, T]
        y = self.net(y).transpose(1, 2).contiguous()
        x = residual + y
        return x.transpose(1, 2).contiguous()


class TFARUnit1D(nn.Module):
    def __init__(
        self,
        in_channels,
        kernel_size=4,
    ):
        super().__init__()
        self.W1 = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=kernel_size,
                    padding="same",
                    groups=in_channels,
                ),
                nn.GroupNorm(1, in_channels),
            ]
        )
        self.W2 = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=kernel_size,
                    padding="same",
                    groups=in_channels,
                ),
                nn.GroupNorm(1, in_channels),
            ]
        )
        self.W3 = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=kernel_size,
                    padding="same",
                    groups=in_channels,
                ),
                nn.GroupNorm(1, in_channels),
            ]
        )

    def forward(self, m, n):
        target_size = m.shape[-1]
        att = torch.sigmoid(self.W1(n))
        att = nn.functional.interpolate(att, size=target_size, mode="nearest")
        f1 = self.W2(m)
        f2 = self.W3(n)
        f2 = nn.functional.interpolate(f2, size=target_size, mode="nearest")
        result = att * f1 + f2
        return result


class TFAR1D(nn.Module):
    def __init__(self, channels, num_levels):
        super().__init__()
        self.channels = channels
        self.num_levels = num_levels
        self.stage1 = nn.ModuleList([TFARUnit1D(channels) for _ in range(num_levels)])
        self.stage2 = nn.ModuleList(
            [TFARUnit1D(channels) for _ in range(num_levels - 1)]
        )

    def forward(self, A_G, A_s):
        assert len(A_s) == self.num_levels

        A_p = []
        for i in range(self.num_levels):
            A_i = self.stage1[i](A_s[i], A_G)
            A_p.append(A_i)
        x = A_p[-1]
        for i in range(self.num_levels - 2, -1, -1):
            x = self.stage2[i](A_p[i], x) + A_s[i]
        return x


class VideoProccesing(nn.Module):
    def __init__(
        self,
        input_channels,
        hidden_dim,
        kernel_size,
        stride,
        conv_layers,
        num_heads=4,
        ffn_expansion=4,
        dropout=0.1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=input_channels,
            out_channels=hidden_dim,
            kernel_size=1,
        )
        self.prelu1 = nn.PReLU()
        self.norm1 = nn.BatchNorm1d(hidden_dim)
        self.downsample = nn.ModuleList()
        self.q = conv_layers
        for i in range(conv_layers):
            self.downsample.append(
                ConvBlock1D(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    stride=stride if i != 0 else 1,
                    groups=hidden_dim,
                )
            )

        self.transformer = VPTransformerBlock(
            dim=hidden_dim, num_heads=num_heads, ffn_a=ffn_expansion, dropout=dropout
        )
        self.tf_reconstruction = TFAR1D(hidden_dim, self.q)
        self.final_conv = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=hidden_dim,
                    out_channels=input_channels,
                    kernel_size=1,
                ),
                nn.PReLU(),
                nn.GroupNorm(1, input_channels),
            ]
        )

    def forward(self, x):
        B, C, T = x.shape
        x = self.conv(x)
        x = self.prelu1(x)
        x = self.norm1(x)
        out = []
        for block in self.downsample:
            x_i = block(x)
            x = x_i
            out.append(x_i)
        x = out[-1]
        for x_i in out[:-1]:
            x = x + nn.functional.adaptive_avg_pool1d(x_i, output_size=x.shape[-1:])
        x = self.transformer(x)
        x = self.tf_reconstruction(x, out)
        x = self.final_conv(x)

        return x
