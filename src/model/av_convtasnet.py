import torch
from torch import nn
from torch.nn import Sequential

from src.model.convtasnet import ConvTasNet, Separator, TCNConvBlock, TConvNet


class VisualEncoder(nn.Module):
    def __init__(self, video_dim, hidden_dim, output_dim, kernel_size, output_l):
        super().__init__()
        self.output_l = output_l
        self.encoder = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=video_dim, out_channels=hidden_dim, kernel_size=1
                ),
                nn.PReLU(),
                nn.Conv1d(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    kernel_size=kernel_size,
                    padding="same",
                    groups=hidden_dim,
                ),
                nn.Conv1d(
                    in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=1
                ),
                nn.PReLU(),
                nn.Conv1d(
                    in_channels=hidden_dim, out_channels=output_dim, kernel_size=1
                ),
                nn.PReLU(),
            ]
        )
        self.upsample = nn.ConvTranspose1d(
            in_channels=output_dim,
            out_channels=output_dim,
            kernel_size=80,
            stride=80,
            padding=0,
            output_padding=0,
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.encoder(x)
        x = self.upsample(x)
        x = x[..., : self.output_l]
        return x


class AV_Separator(Separator):
    def __init__(self, video_dim, video_hidden, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visual_enc = VisualEncoder(
            video_dim=video_dim,
            output_dim=self.sc_channels,
            hidden_dim=video_hidden,
            kernel_size=3,
            output_l=3999,  # TODO: Fix this
        )
        self.fusion = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=2 * self.sc_channels,
                    out_channels=self.sc_channels,
                    kernel_size=1,
                )
            ]
        )

    def forward(self, x, video_emb):
        B, N, L = x.shape
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = x.transpose(1, 2)
        x = self.input_conv(x)
        x = self.tcn(x)
        video_emb = self.visual_enc(video_emb)
        x = torch.cat([x, video_emb], dim=1)
        x = self.fusion(x)
        x = self.mask_conv(x)
        x = x.view(B, self.num_sources, self.input_channels, L)
        x = torch.sigmoid(x)
        return x


class AV_ConvTasNet(ConvTasNet):
    """
    Implementation of the audio visual convtasnet
    inspired by https://arxiv.org/pdf/1904.03760
    """

    def __init__(self, video_dim, video_hidden, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.separator = AV_Separator(
            input_channels=self.encoder_channels,
            bottleneck_channels=self.bottleneck_channels,
            sc_channels=self.sc_channels,
            hidden_size=self.hidden_size,
            kernel_size=self.kernel_size,
            num_blocks=self.num_blocks,
            num_repeats=self.num_repeats,
            num_sources=self.num_sources,
            video_dim=video_dim,
            video_hidden=video_hidden,
        )

    def _frw(self, mix, video_emb):
        x = mix
        B, _, T = x.shape
        padding = (T - self.encoder_kernel_stride) % self.encoder_kernel_stride
        padding = (self.encoder_kernel_stride - padding) % self.encoder_kernel_stride
        x = nn.functional.pad(x, (0, padding))
        x_enc = self.relu(self.encoder(x))
        masks = self.separator(x_enc, video_emb)
        x_masked = x_enc.unsqueeze(1) * masks
        B, sources, N, L = x_masked.shape
        x_masked = x_masked.view(B * sources, N, L)
        reconstructed = self.decoder(x_masked)
        reconstructed = reconstructed.view(B, sources, -1)
        reconstructed = reconstructed[..., :T]
        return reconstructed

    def forward(self, mix, emb_s1, emb_s2, **batch):
        print(mix.shape)
        print(emb_s1.shape)

        raise ValueError()
        est_s1 = self._frw(mix, emb_s1)
        est_s2 = self._frw(mix, emb_s2)
        return {"est_s1": est_s1, "est_s2": est_s2}
