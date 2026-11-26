import math

import torch
import torch.nn.functional as F
from sru import SRU
from torch import nn


class DualPathRNN(nn.Module):
    def __init__(
        self,
        input_channels,
        hidden_dim,
        kernel_size=8,
        stride=1,
        num_layers=1,
        bidirectional=True,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.stride = stride
        self.num_layers = num_layers
        self.unfold = nn.Unfold(kernel_size=(kernel_size, 1), stride=(stride, 1))
        self.freq_rnn = SRU(
            input_size=input_channels * kernel_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
        )

        self.freq_conv = nn.Sequential(
            *[
                nn.Conv1d(self.hidden_dim * 2, self.hidden_dim * 4, kernel_size=1),
                nn.PReLU(),
                nn.GroupNorm(1, hidden_dim * 4),
                nn.Conv1d(self.hidden_dim * 4, self.hidden_dim * 2, kernel_size=1),
            ]
        )

        self.time_conv = nn.Sequential(
            *[
                nn.Conv1d(self.hidden_dim * 2, self.hidden_dim * 4, kernel_size=1),
                nn.PReLU(),
                nn.GroupNorm(1, hidden_dim * 4),
                nn.Conv1d(self.hidden_dim * 4, self.hidden_dim * 2, kernel_size=1),
            ]
        )

        self.freq_linear = nn.ConvTranspose1d(
            hidden_dim * 2, input_channels, kernel_size=kernel_size, stride=stride
        )
        self.time_linear = nn.ConvTranspose1d(
            hidden_dim * 2, input_channels, kernel_size=kernel_size, stride=stride
        )

        self.time_rnn = SRU(
            input_size=input_channels * kernel_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
        )
        self.freq_norm = nn.LayerNorm(input_channels)
        self.time_norm = nn.LayerNorm(input_channels)

        self.freq_unfold = nn.Unfold(kernel_size=(1, kernel_size), stride=(1, stride))
        self.time_unfold = nn.Unfold(kernel_size=(kernel_size, 1), stride=(stride, 1))

    def _process_freq(self, x):
        B, C, T, F = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.freq_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(B * T, C, 1, F)
        x = self.freq_unfold(x)  # [B*T, C*K, L]
        x = x.permute(2, 0, 1).contiguous()
        x = self.freq_rnn(x)[0]
        x = x.permute(1, 0, 2).contiguous()
        x = x.transpose(1, 2).contiguous()  # [B*T, rnn_out_ch, L1]
        x = self.freq_conv(x)
        x = self.freq_linear(x)  # [B*T, C, L1]
        x = x.reshape(B, T, C, F)
        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def _process_time(self, x):
        B, C, T, F = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.time_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.reshape(B * F, C, T, 1)
        x = self.time_unfold(x)  # [B*F,C*K,L]
        x = x.transpose(1, 2).contiguous()
        x = x.permute(1, 0, 2).contiguous()
        x = self.time_rnn(x)[0]
        x = x.permute(1, 0, 2).contiguous()
        x = x.transpose(1, 2).contiguous()
        x = self.time_conv(x)
        x = self.time_linear(x)
        x = x.reshape(B, F, C, T)
        x = x.permute(0, 2, 3, 1).contiguous()
        return x

    def forward(self, x):
        B, C, T, F = x.shape
        new_T = (
            math.ceil((T - self.kernel_size) / self.stride) * self.stride
            + self.kernel_size
        )
        new_F = (
            math.ceil((F - self.kernel_size) / self.stride) * self.stride
            + self.kernel_size
        )
        x = nn.functional.pad(x, (0, new_F - F, 0, new_T - T))
        res = x
        x = self._process_freq(x) + res
        res1 = x
        x = self._process_time(x) + res1
        return x[..., :T, :F]


"""
CHANGE THIS FOR YOUR IMPLEMETNSTORKGIOJIOGJOIJGOIgiorjgoijeriog
!!!
"""


class TFDomainSelfAttention(nn.Module):
    def __init__(
        self,
        in_chan,
        n_head=4,
        hid_chan=4,
        dim: int = 3,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.in_chan = in_chan
        self.n_head = n_head
        self.hid_chan = hid_chan
        self.dim = dim

        assert self.in_chan % self.n_head == 0

        self.Queries = nn.ModuleList()
        self.Keys = nn.ModuleList()
        self.Values = nn.ModuleList()

        for _ in range(self.n_head):
            self.Queries.append(
                nn.Sequential(
                    *[
                        nn.Conv2d(
                            in_channels=self.in_chan,
                            out_channels=self.hid_chan,
                            kernel_size=1,
                            padding="same",
                        ),
                        nn.PReLU(),
                        nn.GroupNorm(1, self.hid_chan),
                    ]
                )
            )
            self.Keys.append(
                nn.Sequential(
                    *[
                        nn.Conv2d(
                            in_channels=self.in_chan,
                            out_channels=self.hid_chan,
                            kernel_size=1,
                            padding="same",
                        ),
                        nn.PReLU(),
                        nn.GroupNorm(1, self.hid_chan),
                    ]
                )
            )
            self.Values.append(
                nn.Sequential(
                    *[
                        nn.Conv2d(
                            in_channels=self.in_chan,
                            out_channels=self.in_chan // self.n_head,
                            kernel_size=1,
                            padding="same",
                        ),
                        nn.PReLU(),
                        nn.GroupNorm(1, self.in_chan // self.n_head),
                    ]
                )
            )

        self.attn_concat_proj = nn.Sequential(
            *[
                nn.Conv2d(
                    in_channels=self.in_chan,
                    out_channels=self.in_chan,
                    kernel_size=1,
                    padding="same",
                )
            ]
        )

    def forward(self, x: torch.Tensor):
        batch_size, _, time, freq = x.size()
        residual = x
        all_Q = [q(x) for q in self.Queries]
        all_K = [k(x) for k in self.Keys]
        all_V = [v(x) for v in self.Values]
        Q = torch.cat(all_Q, dim=0)
        K = torch.cat(all_K, dim=0)
        V = torch.cat(all_V, dim=0)
        Q = Q.transpose(1, 2).flatten(start_dim=2)
        K = K.transpose(1, 2).flatten(start_dim=2)
        V = V.transpose(1, 2)
        old_shape = V.shape
        V = V.flatten(start_dim=2)
        emb_dim = Q.shape[-1]
        attn_mat = torch.matmul(Q, K.transpose(1, 2)) / (emb_dim**0.5)
        attn_mat = F.softmax(attn_mat, dim=2)
        V = torch.matmul(attn_mat, V)
        V = V.reshape(old_shape)
        V = V.transpose(1, 2)
        emb_dim = V.shape[1]
        x = V.view([self.n_head, batch_size, emb_dim, time, freq])
        x = x.transpose(0, 1).contiguous()
        x = x.view([batch_size, self.n_head * emb_dim, time, freq])
        x = self.attn_concat_proj(x)
        x = x + residual
        return x


class TFARUnit(nn.Module):
    def __init__(
        self,
        in_channels,
        kernel_size=4,
    ):
        super().__init__()
        self.W1 = nn.Sequential(
            *[
                nn.Conv2d(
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
                nn.Conv2d(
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
                nn.Conv2d(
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
        target_size = m.shape[-2:]
        att = torch.sigmoid(self.W1(n))
        att = F.interpolate(att, size=target_size, mode="nearest")
        f1 = self.W2(m)
        f2 = self.W3(n)
        f2 = F.interpolate(f2, size=target_size, mode="nearest")
        result = att * f1 + f2
        return result


class TFAR(nn.Module):
    def __init__(self, channels, num_levels):
        super().__init__()
        self.channels = channels
        self.num_levels = num_levels
        self.stage1 = nn.ModuleList([TFARUnit(channels) for _ in range(num_levels)])
        self.stage2 = nn.ModuleList([TFARUnit(channels) for _ in range(num_levels - 1)])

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


class ConvBlock(nn.Module):
    def __init__(self, channels, kernel_size, stride, groups):
        super().__init__()
        self.pad = nn.ZeroPad2d(
            (
                (kernel_size - 1) // 2,
                kernel_size // 2,
                (kernel_size - 1) // 2,
                kernel_size // 2,
            )
        )
        self.conv = nn.Conv2d(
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


class RTFSBlock(nn.Module):
    def __init__(
        self,
        input_channels,
        hidden_dim,
        kernel_size,
        stride,
        conv_layers,
        rnn_hidden,
        rnn_kernel_size=8,
        rnn_stride=1,
        rnn_num_layers=1,
    ):
        super().__init__()
        self.gateway = nn.Sequential(
            *[
                nn.Conv2d(
                    in_channels=input_channels,
                    out_channels=input_channels,
                    kernel_size=1,
                    padding="same",
                ),
                nn.PReLU(),
            ]
        )
        self.conv = nn.Conv2d(
            in_channels=input_channels,
            out_channels=hidden_dim,
            kernel_size=1,
        )
        self.prelu1 = nn.PReLU()
        self.norm1 = nn.GroupNorm(num_groups=1, num_channels=hidden_dim)
        self.downsample = nn.ModuleList()
        self.q = conv_layers
        for i in range(conv_layers):
            self.downsample.append(
                ConvBlock(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    stride=stride if i != 0 else 1,
                    groups=hidden_dim,
                )
            )
        self.dprnn = DualPathRNN(
            input_channels=hidden_dim,
            hidden_dim=rnn_hidden,
            kernel_size=rnn_kernel_size,
            stride=rnn_stride,
            num_layers=rnn_num_layers,
        )
        self.tfattn = TFDomainSelfAttention(in_chan=hidden_dim)
        self.tf_reconstruction = TFAR(hidden_dim, self.q)
        self.final_conv = nn.Sequential(
            *[
                nn.Conv2d(
                    in_channels=hidden_dim,
                    out_channels=input_channels,
                    kernel_size=1,
                ),
                nn.PReLU(),
                nn.GroupNorm(1, input_channels),
            ]
        )

    def forward(self, x):
        B, C, T, F = x.shape
        res = self.gateway(x)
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
            x = x + nn.functional.adaptive_avg_pool2d(x_i, output_size=x.shape[-2:])
        x = self.dprnn(x)
        x = self.tfattn(x)
        x = self.tf_reconstruction(x, out)
        x = self.final_conv(x) + res
        return x
