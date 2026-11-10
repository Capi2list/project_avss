import torch
from torch import Tensor, nn
from torchmetrics.functional.audio import scale_invariant_signal_noise_ratio


class SISNRLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, s1, s2, est_s1, est_s2, **batch):
        sisnr1 = scale_invariant_signal_noise_ratio(
            s1, est_s1
        ) + scale_invariant_signal_noise_ratio(s2, est_s2)
        sisnr2 = scale_invariant_signal_noise_ratio(
            s1, est_s2
        ) + scale_invariant_signal_noise_ratio(s1, est_s2)
        best_sisnr = torch.maximum(sisnr1, sisnr2)
        return {"loss": -best_sisnr.mean() / 2}
