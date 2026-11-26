import torch
from torch import nn


class AudioEncoder(nn.Module):
    """
    Audio Encoder for RTSF net
    transforms raw audio into
    (B, output_channels, T, F)
    """

    def __init__(
        self,
        n_fft=256,
        hop_length=128,
        kernel_size=3,
        stride=1,
        output_channels=256,
        bias=False,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.kernel_size = kernel_size
        self.stride = stride
        self.bias = bias
        self.input_channels = output_channels
        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=output_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding="same",
            bias=bias,
        )
        self.relu = nn.ReLU()
        self.norm = nn.GroupNorm(1, output_channels)

    def forward(self, x):
        x = x.squeeze(1)
        x = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=torch.hann_window(self.n_fft).to(x.device),
            return_complex=True,
        )
        x = torch.stack([x.real, x.imag], dim=1).transpose(2, 3)
        x = self.conv(x)
        x = self.relu(x)
        x = self.norm(x)
        return x
