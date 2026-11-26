import torch
from torch import nn


def masked_si_snr(prediction, target, audio_lengths=None, eps=1e-8):
    """SI-SNR per item; padded audio samples do not affect the score."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target audio must have the same shape")
    prediction = prediction.float()
    target = target.float()
    samples = prediction.shape[-1]
    if audio_lengths is None:
        valid = torch.ones_like(target)
    else:
        lengths = audio_lengths.to(device=target.device, dtype=torch.long)
        if (
            lengths.shape != (target.shape[0],)
            or (lengths < 1).any()
            or (lengths > samples).any()
        ):
            raise ValueError("audio_lengths must contain valid sample counts")
        valid = torch.arange(samples, device=target.device)[None, :] < lengths[:, None]
        while valid.ndim < target.ndim:
            valid = valid.unsqueeze(1)
        valid = valid.to(target.dtype)
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1)
    prediction = (
        prediction - (prediction * valid).sum(dim=-1, keepdim=True) / count
    ) * valid
    target = (target - (target * valid).sum(dim=-1, keepdim=True) / count) * valid
    scale = (prediction * target).sum(dim=-1, keepdim=True) / target.square().sum(
        dim=-1, keepdim=True
    ).clamp_min(eps)
    projected = scale * target
    noise = prediction - projected
    score = 10 * torch.log10(
        (projected.square().sum(dim=-1) + eps) / (noise.square().sum(dim=-1) + eps)
    )
    return score.reshape(score.shape[0], -1).mean(dim=-1)


class FixedSISNRLoss(nn.Module):
    """Keep the correspondence emb_s1 -> s1 and emb_s2 -> s2; no PIT."""

    def forward(self, s1, s2, est_s1, est_s2, audio_lengths=None, **batch):
        first = masked_si_snr(est_s1, s1, audio_lengths)
        second = masked_si_snr(est_s2, s2, audio_lengths)
        return {"loss": -(first + second).mean() / 2}