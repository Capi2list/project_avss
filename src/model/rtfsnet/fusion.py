import torch
from torch import nn


class CAFBlock(nn.Module):
    def __init__(self, audio_channels, video_channels, num_heads=4):
        super().__init__()
        self.Ca = audio_channels
        self.Cv = video_channels
        self.num_heads = num_heads

        assert self.Cv % self.Ca == 0

        self.audio_conv1 = nn.Sequential(
            *[
                nn.Conv2d(
                    in_channels=self.Ca,
                    out_channels=self.Ca,
                    kernel_size=1,
                    groups=self.Ca,
                ),
                nn.GroupNorm(1, self.Ca),
            ]
        )
        self.audio_conv2 = nn.Sequential(
            *[
                nn.Conv2d(
                    in_channels=self.Ca,
                    out_channels=self.Ca,
                    kernel_size=1,
                    groups=self.Ca,
                ),
                nn.GroupNorm(1, self.Ca),
                nn.ReLU(),
            ]
        )
        self.video_conv1 = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=self.Cv,
                    out_channels=self.Ca * self.num_heads,
                    kernel_size=1,
                    groups=self.Ca,
                ),
                nn.GroupNorm(1, self.Ca * self.num_heads),
            ]
        )
        self.video_key = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=self.Cv,
                    out_channels=self.Ca,
                    kernel_size=1,
                    groups=self.Ca,
                ),
                nn.GroupNorm(1, self.Ca),
            ]
        )

    def forward(self, audio, video):
        B, Ca, Ta, Freq = audio.shape
        _, Cv, Tv = video.shape

        a_val = self.audio_conv1(audio)
        a_gate = self.audio_conv2(audio)

        v_heads = self.video_conv1(video)
        v_heads = v_heads.reshape(B, Ca, self.num_heads, Tv)
        v_heads = v_heads.mean(dim=2)

        v_attn = torch.softmax(v_heads, dim=1)
        v_key = self.video_key(video)  # [B, Ca, Tv]

        v_attn = torch.nn.functional.interpolate(v_attn, size=Ta, mode="nearest")
        v_key = torch.nn.functional.interpolate(v_key, size=Ta, mode="nearest")

        f1 = v_attn.unsqueeze(-1) * a_val
        f2 = v_key.unsqueeze(-1) * a_gate
        out = f1 + f2
        return out
