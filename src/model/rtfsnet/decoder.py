import torch
from torch import nn


class Decoder(nn.Module):
    def __init__(
        self,
        n_fft=256,
        hop_length=128,
        kernel_size=3,
        stride=1,
        input_channels=256,
        bias=False,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.kernel_size = kernel_size
        self.stride = stride
        self.bias = bias
        self.input_channels = input_channels
        self.decoder = nn.ConvTranspose2d(
            in_channels=input_channels,
            out_channels=2,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=1,
            bias=self.bias,
        )

    def forward(self, x):
        x = self.decoder(x)
        spec = torch.complex(x[:, 0], x[:, 1])
        spec = spec.transpose(1, 2)
        x = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=torch.hann_window(self.n_fft).to(x.device),
        )
        return x.unsqueeze(1)
