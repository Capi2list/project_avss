import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def sinusoidal_positions(length, channels, device, dtype):
    positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    frequencies = torch.exp(
        torch.arange(0, channels, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / channels)
    )
    angles = positions * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1).to(dtype)


def safe_padding_mask(valid):
    padding = ~valid
    padding = padding.clone()
    padding[padding.all(dim=-1), 0] = False
    return padding


class VisualTemporalBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, 3, padding=1, groups=channels)
        self.pointwise = nn.Conv1d(channels, channels, 1)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x, valid):
        residual = x
        x = self.pointwise(self.depthwise(x.transpose(1, 2))).transpose(1, 2)
        x = residual + F.relu(self.norm(x))
        return x * valid.unsqueeze(-1)


class CrossModalTransformer(nn.Module):
    def __init__(self, channels, num_heads, feedforward_dim, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.feedforward = nn.Sequential(
            nn.Linear(channels, feedforward_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, channels),
            nn.Dropout(dropout),
        )

    def forward(self, audio, visual, padding):
        fused, _ = self.attention(
            query=visual,
            key=audio,
            value=audio,
            key_padding_mask=padding,
            need_weights=False,
        )
        x = self.norm1(audio + self.dropout(fused))
        return self.norm2(x + self.feedforward(x))


class AVSepFormer(nn.Module):
    """Visual-conditioned target extraction, adapted to two-source AVSS batches.

    Inputs: mix [B, 1, T], mouth embeddings [B, Tv, video_dim].
    The same target extractor is used for both people. Audio encoding and
    intra-chunk transformers are evaluated once and shared between the targets.
    """

    def __init__(
        self,
        channels=256,
        video_dim=512,
        encoder_kernel_size=16,
        encoder_stride=8,
        chunk_size=160,
        chunk_hop=80,
        num_heads=8,
        num_intra_layers=8,
        num_inter_layers=7,
        feedforward_dim=1024,
        num_visual_layers=5,
        dropout=0.1,
        gradient_checkpointing=False,
    ):
        super().__init__()
        if channels % 4 or channels % num_heads:
            raise ValueError("channels must be divisible by 4 and num_heads")
        if not 0 < chunk_hop <= chunk_size:
            raise ValueError("Expected 0 < chunk_hop <= chunk_size")
        if not 0 < encoder_stride <= encoder_kernel_size:
            raise ValueError("Expected 0 < encoder_stride <= encoder_kernel_size")
        self.channels = channels
        self.video_dim = video_dim
        self.encoder_kernel_size = encoder_kernel_size
        self.encoder_stride = encoder_stride
        self.chunk_size = chunk_size
        self.chunk_hop = chunk_hop
        self.chunk_left_pad = (chunk_size - chunk_hop) // 2
        self.gradient_checkpointing = gradient_checkpointing
        self.encoder = nn.Conv1d(
            1, channels, encoder_kernel_size, stride=encoder_stride, bias=False
        )
        self.audio_norm = nn.LayerNorm(channels)
        self.visual_projection = nn.Linear(video_dim, channels)
        self.visual_blocks = nn.ModuleList(
            [VisualTemporalBlock(channels) for _ in range(num_visual_layers)]
        )

        def transformer_layer():
            return nn.TransformerEncoderLayer(
                d_model=channels,
                nhead=num_heads,
                dim_feedforward=feedforward_dim,
                dropout=dropout,
                activation="relu",
                batch_first=True,
            )

        self.intra = nn.ModuleList(
            [transformer_layer() for _ in range(num_intra_layers)]
        )
        self.cross_modal = CrossModalTransformer(
            channels, num_heads, feedforward_dim, dropout
        )
        self.inter = nn.ModuleList(
            [transformer_layer() for _ in range(num_inter_layers)]
        )
        self.mask_projection = nn.Linear(channels, channels)
        self.decoder = nn.ConvTranspose1d(
            channels, 1, encoder_kernel_size, stride=encoder_stride, bias=False
        )

    def _run_layer(self, layer, *args, **kwargs):
        if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(layer, *args, use_reentrant=False, **kwargs)
        return layer(*args, **kwargs)

    def _segment(self, features, frame_lengths):
        batch_size, _, frames = features.shape
        num_chunks = (frames + self.chunk_hop - 1) // self.chunk_hop
        padded_frames = (num_chunks - 1) * self.chunk_hop + self.chunk_size
        right = padded_frames - frames - self.chunk_left_pad
        chunks = (
            F.pad(features, (self.chunk_left_pad, right))
            .unfold(-1, self.chunk_size, self.chunk_hop)
            .permute(0, 2, 3, 1)
        )
        offsets = torch.arange(num_chunks, device=features.device) * self.chunk_hop
        positions = (
            offsets[:, None]
            + torch.arange(self.chunk_size, device=features.device)
            - self.chunk_left_pad
        )
        chunk_lengths = (frame_lengths + self.chunk_hop - 1) // self.chunk_hop
        chunk_valid = (
            torch.arange(num_chunks, device=features.device)[None, :]
            < chunk_lengths[:, None]
        )
        valid = (
            (positions[None, :, :] >= 0)
            & (positions[None, :, :] < frame_lengths[:, None, None])
            & chunk_valid[:, :, None]
        )
        return chunks * valid.unsqueeze(-1), valid, chunk_valid

    def _overlap_add(self, chunks, valid, frames):
        batch_size, num_chunks, chunk_size, channels = chunks.shape
        padded_frames = (num_chunks - 1) * self.chunk_hop + chunk_size
        values = (chunks * valid.unsqueeze(-1)).permute(0, 3, 2, 1)
        values = values.reshape(batch_size, channels * chunk_size, num_chunks)
        output = F.fold(
            values,
            output_size=(1, padded_frames),
            kernel_size=(1, chunk_size),
            stride=(1, self.chunk_hop),
        ).squeeze(2)
        counts = F.fold(
            valid.transpose(1, 2).to(chunks.dtype),
            output_size=(1, padded_frames),
            kernel_size=(1, chunk_size),
            stride=(1, self.chunk_hop),
        ).squeeze(2)
        output = output / counts.clamp_min(1)
        return output[..., self.chunk_left_pad : self.chunk_left_pad + frames]

    def _positions(self, num_chunks, device, dtype):
        within = sinusoidal_positions(
            self.chunk_size, self.channels // 2, device, dtype
        )
        between = sinusoidal_positions(num_chunks, self.channels // 2, device, dtype)
        position_2d = torch.cat(
            [
                within[None, :, :].expand(num_chunks, -1, -1),
                between[:, None, :].expand(-1, self.chunk_size, -1),
            ],
            dim=-1,
        )
        return position_2d, position_2d[:, self.chunk_size // 2, :]

    def _prepare_audio(self, mix, audio_lengths):
        if mix.ndim != 3 or mix.shape[1] != 1 or mix.shape[-1] == 0:
            raise ValueError("mix must have shape [B, 1, T] with T > 0")
        batch_size, _, samples = mix.shape
        if audio_lengths is None:
            audio_lengths = torch.full((batch_size,), samples, device=mix.device)
        audio_lengths = audio_lengths.to(device=mix.device, dtype=torch.long)
        if (
            audio_lengths.shape != (batch_size,)
            or (audio_lengths < 1).any()
            or (audio_lengths > samples).any()
        ):
            raise ValueError(
                "audio_lengths must contain valid sample counts, one per item"
            )
        sample_valid = (
            torch.arange(samples, device=mix.device)[None, :] < audio_lengths[:, None]
        )
        mix = mix * sample_valid[:, None, :]
        padding = max(0, self.encoder_kernel_size - samples)
        padding += (
            -(samples + padding - self.encoder_kernel_size)
        ) % self.encoder_stride
        encoded = F.relu(self.encoder(F.pad(mix, (0, padding))))
        frame_lengths = (
            audio_lengths.clamp_min(self.encoder_kernel_size)
            - self.encoder_kernel_size
            + self.encoder_stride
            - 1
        ) // self.encoder_stride + 1
        normalized = self.audio_norm(encoded.transpose(1, 2)).transpose(1, 2)
        chunks, valid, chunk_valid = self._segment(normalized, frame_lengths)
        num_chunks = chunks.shape[1]
        position_2d, visual_position = self._positions(
            num_chunks, chunks.device, chunks.dtype
        )
        chunks = (chunks + position_2d) * valid.unsqueeze(-1)
        intra_valid = valid.reshape(batch_size * num_chunks, self.chunk_size)
        padding_mask = safe_padding_mask(intra_valid)
        x = chunks.reshape(batch_size * num_chunks, self.chunk_size, self.channels)
        for layer in self.intra:
            x = self._run_layer(layer, x, src_key_padding_mask=padding_mask)
            x = x * intra_valid.unsqueeze(-1)
        x = x.reshape(batch_size, num_chunks, self.chunk_size, self.channels)
        return encoded, x, valid, chunk_valid, visual_position, sample_valid

    def _prepare_visual(self, embeddings, video_lengths, chunk_valid, position):
        batch_size, num_chunks = chunk_valid.shape
        if (
            embeddings.ndim != 3
            or embeddings.shape[0] != batch_size
            or embeddings.shape[-1] != self.video_dim
            or embeddings.shape[1] == 0
        ):
            raise ValueError(
                f"Embeddings must have shape [B, Tv, {self.video_dim}] with Tv > 0"
            )
        if video_lengths is None:
            video_lengths = torch.full(
                (batch_size,), embeddings.shape[1], device=embeddings.device
            )
        video_lengths = video_lengths.to(device=embeddings.device, dtype=torch.long)
        if (
            video_lengths.shape != (batch_size,)
            or (video_lengths < 1).any()
            or (video_lengths > embeddings.shape[1]).any()
        ):
            raise ValueError(
                "video_lengths must contain valid frame counts, one per item"
            )
        valid = (
            torch.arange(embeddings.shape[1], device=embeddings.device)[None, :]
            < video_lengths[:, None]
        )
        x = self.visual_projection(embeddings) * valid.unsqueeze(-1)
        for layer in self.visual_blocks:
            x = layer(x, valid)
        aligned = []
        for item, video_length, chunks in zip(
            x, video_lengths.tolist(), chunk_valid.sum(dim=1).tolist()
        ):
            item = item[:video_length].transpose(0, 1).unsqueeze(0)
            item = F.interpolate(item, size=chunks, mode="linear", align_corners=False)
            aligned.append(
                F.pad(item[0].transpose(0, 1), (0, 0, 0, num_chunks - chunks))
            )
        return (torch.stack(aligned) + position) * chunk_valid.unsqueeze(-1)

    def _extract_target(self, prepared, embeddings, video_lengths):
        encoded, chunks, valid, chunk_valid, visual_position, sample_valid = prepared
        batch_size, num_chunks, chunk_size, channels = chunks.shape
        visual = self._prepare_visual(
            embeddings, video_lengths, chunk_valid, visual_position
        )
        audio = chunks.transpose(1, 2).reshape(
            batch_size * chunk_size, num_chunks, channels
        )
        visual = visual[:, None, :, :].expand(-1, chunk_size, -1, -1).reshape_as(audio)
        inter_valid = valid.transpose(1, 2).reshape(batch_size * chunk_size, num_chunks)
        padding_mask = safe_padding_mask(inter_valid)
        x = self._run_layer(self.cross_modal, audio, visual, padding_mask)
        x = x * inter_valid.unsqueeze(-1)
        for layer in self.inter:
            x = self._run_layer(layer, x, src_key_padding_mask=padding_mask)
            x = x * inter_valid.unsqueeze(-1)
        masks = self.mask_projection(x).sigmoid()
        masks = masks.reshape(batch_size, chunk_size, num_chunks, channels).transpose(
            1, 2
        )
        masks = self._overlap_add(masks, valid, encoded.shape[-1])
        waveform = self.decoder(encoded * masks)[..., : sample_valid.shape[-1]]
        return waveform * sample_valid[:, None, :]

    def forward(
        self,
        mix,
        emb_s1,
        emb_s2,
        audio_lengths=None,
        video_lengths_s1=None,
        video_lengths_s2=None,
        **batch,
    ):
        prepared = self._prepare_audio(mix, audio_lengths)
        return {
            "est_s1": self._extract_target(prepared, emb_s1, video_lengths_s1),
            "est_s2": self._extract_target(prepared, emb_s2, video_lengths_s2),
        }

    def extract(self, mix, embeddings, audio_lengths=None, video_lengths=None):
        """Extract one person, without requiring the second person's video"""
        prepared = self._prepare_audio(mix, audio_lengths)
        return self._extract_target(prepared, embeddings, video_lengths)
