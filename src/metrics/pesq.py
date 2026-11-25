import torch
from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality

from src.metrics.base_metric import BaseMetric


class PESQMetric(BaseMetric):
    def __init__(self, fs=16000, mode="wb", *args, **kwargs):
        self.fs = fs
        self.mode = mode
        super().__init__(*args, **kwargs)

    def __call__(self, s1, s2, est_s1, est_s2, mix, **kwargs):
        pesq1 = perceptual_evaluation_speech_quality(
            est_s1, s1, fs=self.fs, mode=self.mode
        )
        pesq2 = perceptual_evaluation_speech_quality(
            est_s2, s2, fs=self.fs, mode=self.mode
        )
        return (pesq1.mean() + pesq2.mean()) / 2
