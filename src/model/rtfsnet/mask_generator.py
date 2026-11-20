import torch
from torch import nn


class S3Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.conv = nn.Conv2d(
            in_channels=channels, out_channels=channels, kernel_size=1
        )
        self.prelu = nn.PReLU()

    def forward(self, a0, aR):
        m = nn.functional.relu(self.conv(self.prelu(aR)))
        mr, mi = torch.chunk(m, chunks=2, dim=1)
        ar, ai = torch.chunk(a0, chunks=2, dim=1)
        zr = mr * ar - mi * ai
        zi = mr * ai + mi * ar
        z = torch.cat([zr, zi], dim=1)
        return z
