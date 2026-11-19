import torch
from torch import nn


def masked_si_snr(prediction, target, eps=1e-8):
    """
    SI-SNR per item without padded frames
    """
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target audio must have the same shape")    
    prediction = prediction.float()
    target = target.float()
    samples = prediction.shape[-1]
    valid = torch.ones_like(target)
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
    """
    Loss with fixed embedding orders: emb_1 -> s1, emb_2 -> s2 
    """
    def forward(self, s1, s2, emb_1, emb_2, **batch):
        first = masked_si_snr(emb_1, s1)
        second = masked_si_snr(emb_2, s2)
        return {"loss": -(first + second).mean() / 2}