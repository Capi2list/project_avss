import torch
from torch import Tensor, nn
from torchmetrics.functional.audio import scale_invariant_signal_noise_ratio


class SISNRLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, s1, s2, est_s1, est_s2, **batch):
        sisnr = scale_invariant_signal_noise_ratio(
            s1, est_s1
        ) + scale_invariant_signal_noise_ratio(s2, est_s2)
        return {"loss": -sisnr.mean() / 2}
