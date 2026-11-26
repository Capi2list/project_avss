import copy

import torch
from torch import nn

from src.model.rtfsnet.decoder import Decoder
from src.model.rtfsnet.encoder import AudioEncoder
from src.model.rtfsnet.fusion import CAFBlock
from src.model.rtfsnet.mask_generator import S3Block
from src.model.rtfsnet.rtfsblock import RTFSBlock


class RTFSNet(nn.Module):
    """
    Implementation of a RTFS-Net.

    Expects input to be torch.tensor with [B, 1, T] shape.
    """
    
    def __init__(
        self,
        encoder,
        ap_block,
        vp_block,
        rtfs_block,
        fusion,
        s3block,
        decoder,
        shared=True,
        r_repeats=4,
    ):
        super().__init__()
        self.encoder = encoder
        self.ap_block = ap_block
        self.vp_block = vp_block
        self.shared = shared
        if self.shared:
            self.separator = rtfs_block
        else:
            self.separator = nn.ModuleList()
            for _ in range(r_repeats):
                self.separator.append(copy.deepcopy(rtfs_block))
        self.fusion = fusion
        self.mask_generator = s3block
        self.decoder = decoder
        self.n_repeats = r_repeats

    def _frw(self, mix, emb):
        a0 = self.encoder(mix)
        a1 = self.ap_block(a0)
        v1 = self.vp_block(emb)
        a_r = self.fusion(a1, v1)
        for i in range(self.n_repeats):
            if self.shared:
                a_r = self.separator(a_r) + a0
            else:
                a_r = self.separator[i](a_r) + a0
        z = self.mask_generator(a0, a_r)
        output = self.decoder(z)
        return output

    def forward(self, mix, emb_s1, emb_s2, **batch):
        emb_s1 = emb_s1.transpose(1, 2)
        emb_s2 = emb_s2.transpose(1, 2)
        est_s1 = self._frw(mix, emb_s1)
        est_s2 = self._frw(mix, emb_s2)
        return {"est_s1": est_s1, "est_s2": est_s2}
