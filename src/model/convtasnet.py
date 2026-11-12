import torch
from torch import nn
from torch.nn import Sequential


class TCNConvBlock(nn.Module):
    def __init__(
        self,
        input_channels,
        hidden_size,
        sc_channels,
        kernel_size=3,
        dilation=1,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.conv1x1 = nn.Conv1d(
            in_channels=input_channels, out_channels=hidden_size, kernel_size=1
        )
        self.prelu1 = nn.PReLU()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.dconv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=hidden_size,
        )
        self.prelu2 = nn.PReLU()
        self.norm2 = nn.LayerNorm(hidden_size)
        self.skip_connection = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=sc_channels,
            kernel_size=1,
        )
        self.residual = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=input_channels,
            kernel_size=1,
        )

    def forward(self, x):
        res = x
        x = self.conv1x1(x)
        x = self.prelu1(x)
        x = x.transpose(1, 2)
        x = self.norm1(x)
        x = x.transpose(1, 2)

        padding = self.dilation * (self.kernel_size - 1)
        left = padding // 2
        right = padding - left
        x = nn.functional.pad(x, (left, right))

        x = self.dconv(x)
        x = self.prelu2(x)
        x = x.transpose(1, 2)
        x = self.norm2(x)
        x = x.transpose(1, 2)
        sc_x = self.skip_connection(x)
        output = self.residual(x) + res
        return output, sc_x


class TConvNet(nn.Module):
    def __init__(
        self,
        bottleneck_channels,
        sc_channels,
        hidden_size,
        kernel_size=3,
        num_blocks=8,
        num_repeats=3,
    ):
        super().__init__()
        self.blocks = nn.ModuleList()

        for r in range(num_repeats):
            for b in range(num_blocks):
                dilation = 2**b
                block = TCNConvBlock(
                    input_channels=bottleneck_channels,
                    sc_channels=sc_channels,
                    hidden_size=hidden_size,
                    kernel_size=kernel_size,
                    dilation=dilation,
                )
                self.blocks.append(block)

    def forward(self, x):
        skip_connections = []

        for block in self.blocks:
            x, skip = block(x)
            skip_connections.append(skip)
        output = sum(skip_connections)
        return output


class Separator(nn.Module):
    def __init__(
        self,
        input_channels,
        bottleneck_channels,
        sc_channels,
        hidden_size,
        kernel_size=3,
        num_blocks=8,
        num_repeats=3,
        num_sources=2,
    ):
        super().__init__()
        self.num_sources = num_sources
        self.input_channels = input_channels
        self.norm = nn.LayerNorm(input_channels)
        self.sc_channels = sc_channels
        self.input_conv = nn.Conv1d(
            in_channels=input_channels, out_channels=bottleneck_channels, kernel_size=1
        )
        self.tcn = TConvNet(
            bottleneck_channels=bottleneck_channels,
            sc_channels=sc_channels,
            hidden_size=hidden_size,
            kernel_size=kernel_size,
            num_blocks=num_blocks,
            num_repeats=num_repeats,
        )
        self.prelu = nn.PReLU()
        self.mask_conv = nn.Conv1d(
            in_channels=sc_channels,
            out_channels=num_sources * input_channels,
            kernel_size=1,
        )

    def forward(self, x):
        B, N, L = x.shape
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = x.transpose(1, 2)
        x = self.input_conv(x)
        x = self.tcn(x)
        x = self.mask_conv(x)
        x = x.view(B, self.num_sources, self.input_channels, L)
        x = torch.sigmoid(x)
        return x


class ConvTasNet(nn.Module):
    def __init__(
        self,
        encoder_channels,
        encoder_kernel_size,
        encoder_stride,
        bottleneck_channels,
        sc_channels,
        hidden_size,
        kernel_size=3,
        num_blocks=8,
        num_repeats=3,
        num_sources=2,
    ):
        super().__init__()
        self.num_sources = num_sources
        self.encoder_channels = encoder_channels
        self.encoder_kernel_stride = encoder_stride
        self.bottleneck_channels = bottleneck_channels
        self.sc_channels = sc_channels
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.num_blocks = num_blocks
        self.num_repeats = num_repeats
        self.num_sources = num_sources

        self.encoder = nn.Conv1d(
            in_channels=1,
            out_channels=encoder_channels,
            kernel_size=encoder_kernel_size,
            stride=encoder_stride,
        )
        self.relu = nn.ReLU()
        self.separator = Separator(
            input_channels=encoder_channels,
            bottleneck_channels=bottleneck_channels,
            sc_channels=sc_channels,
            hidden_size=hidden_size,
            kernel_size=kernel_size,
            num_blocks=num_blocks,
            num_repeats=num_repeats,
            num_sources=num_sources,
        )
        self.decoder = nn.ConvTranspose1d(
            in_channels=encoder_channels,
            out_channels=1,
            kernel_size=encoder_kernel_size,
            stride=encoder_stride,
        )

    def forward(self, mix, **batch):
        x = mix
        B, _, T = x.shape
        padding = (T - self.encoder_kernel_stride) % self.encoder_kernel_stride
        padding = (self.encoder_kernel_stride - padding) % self.encoder_kernel_stride
        x = nn.functional.pad(x, (0, padding))
        x_enc = self.relu(self.encoder(x))
        masks = self.separator(x_enc)
        x_masked = x_enc.unsqueeze(1) * masks
        B, sources, N, L = x_masked.shape
        x_masked = x_masked.view(B * sources, N, L)
        reconstructed = self.decoder(x_masked)
        reconstructed = reconstructed.view(B, sources, -1)
        reconstructed = reconstructed[..., :T]
        return {"est_s1": reconstructed[:, 0:1, :], "est_s2": reconstructed[:, 1:2, :]}
