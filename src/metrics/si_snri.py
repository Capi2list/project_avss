from typing import List

import torch
from torch import Tensor
from torchmetrics.functional.audio import scale_invariant_signal_noise_ratio

from src.metrics.base_metric import BaseMetric


class SI_SNRIMetric(BaseMetric):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, s1, s2, est_s1, est_s2, mix, **kwargs):
        sisnri = scale_invariant_signal_noise_ratio(
            s1, est_s1
        ) + scale_invariant_signal_noise_ratio(s2, est_s2)
        base1 = scale_invariant_signal_noise_ratio(mix, s1)
        base2 = scale_invariant_signal_noise_ratio(mix, s2)

        base = base1 + base2
        return (sisnri - base).mean() / 2
