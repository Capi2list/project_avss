import torch
from torchmetrics.functional.audio import signal_distortion_ratio

from src.metrics.base_metric import BaseMetric


class SDRiMetric(BaseMetric):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, s1, s2, est_s1, est_s2, mix, **kwargs):
        base_s1 = signal_distortion_ratio(mix, s1)
        base_s2 = signal_distortion_ratio(mix, s2)
        sdr = (
            signal_distortion_ratio(est_s1, s1)
            - base_s1
            + signal_distortion_ratio(est_s2, s2)
            - base_s2
        ) / 2
        return sdr.mean()
