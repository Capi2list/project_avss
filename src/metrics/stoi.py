import torch
from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility

from src.metrics.base_metric import BaseMetric


class STOIPITMetric(BaseMetric):
    def __init__(self, fs=16000, extended=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fs = fs
        self.extended = extended

    def __call__(self, s1, s2, est_s1, est_s2, mix, **kwargs):
        stoi_1 = short_time_objective_intelligibility(
            est_s1, s1, fs=self.fs, extended=self.extended
        )
        stoi_2 = short_time_objective_intelligibility(
            est_s2, s2, fs=self.fs, extended=self.extended
        )

        return (stoi_1 + stoi_2).mean() / 2
