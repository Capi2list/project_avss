# Based on seminar materials

# Don't forget to support cases when target_text == ''

from torchmetrics.functional.audio import (
    scale_invariant_signal_noise_ratio,
    signal_distortion_ratio,
)
from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality
from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility


def calc_wer(target, pred):
    pass


def calc_cer(target, pred):
    pass
