import json
import os
import shutil
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
import wget
from tqdm import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH
from src.utils.visual_embeddings import get_visual_embeddings


class AVSSDataset(BaseDataset):
    """
    url - the downloadble link to AVSS dataset
    emb_dir - path to precalculated (if the folder not empty, it's implied that the embeddings are precalculated)
    visual_encoder - 0_o
    """

    def __init__(
        self,
        part,
        visual_encoder,
        emb_dir=None,
        url=None,
        data_dir=None,
        len=None,
        *args,
        **kwargs
    ):
        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "datasets" / "dla_dataset"
            data_dir.mkdir(exist_ok=True, parents=True)
        if emb_dir is None:
            emb_dir = ROOT_PATH / "data" / "video_emb"
            emb_dir.mkdir(exist_ok=True, parents=True)
        self.url = url
        self.part = part
        self._data_dir = Path(data_dir).expanduser()
        self._emb_dir = Path(emb_dir).expanduser()
        self.visual_encoder = visual_encoder
        self.precalculated_emb = any(self._emb_dir.iterdir())
        if not any(self._data_dir.iterdir()):
            self._load_dataset()
        index = self._create_index(self.part)
        super().__init__(index, *args, **kwargs)

    def _load_dataset(self):
        assert self.url is not None

        arch_path = self._data_dir / "dataset.zip"
        print("Loading dataset")
        wget.download(self.url, str(arch_path))
        shutil.unpack_archive(str(arch_path), str(self._data_dir))
        arch_path.unlink()

    def _create_index(self, part):
        index = []
        audio_dir = self._data_dir / "audio" / part
        mouth_dir = self._data_dir / "mouths"
        mix_dir = audio_dir / "mix"
        s1_dir = audio_dir / "s1"
        s2_dir = audio_dir / "s2"

        for audio_path in tqdm(list(mix_dir.iterdir())):
            filename = audio_path.name

            s1_path = s1_dir / filename
            s2_path = s2_dir / filename
            info = sf.info(str(audio_path))
            audio_len = info.frames / info.samplerate
            emb_name = filename.split("_")
            emb_name[1] = emb_name[1].split(".")[0]
            if os.path.exists(self._emb_dir / (emb_name[0] + ".pt")):
                embedding_s1 = torch.load(
                    self._emb_dir / (emb_name[0] + ".pt"), weights_only=True
                )
            else:
                embedding_s1 = get_visual_embeddings(
                    mouth_dir / (emb_name[0] + ".npz"), self.visual_encoder, 1
                )
                torch.save(embedding_s1, self._emb_dir / (emb_name[0] + ".pt"))
            if os.path.exists(self._emb_dir / (emb_name[1] + ".pt")):
                embedding_s2 = torch.load(
                    self._emb_dir / (emb_name[1] + ".pt"), weights_only=True
                )
            else:
                embedding_s2 = get_visual_embeddings(
                    mouth_dir / (emb_name[1] + ".npz"), self.visual_encoder, 1
                )
                torch.save(embedding_s2, self._emb_dir / (emb_name[1] + ".pt"))
            index.append(
                {
                    "mix_path": str(audio_path.absolute().resolve()),
                    "s1_path": str(s1_path.absolute().resolve()),
                    "s2_path": str(s2_path.absolute().resolve()),
                    "audio_len": audio_len,
                    "video_s1": embedding_s1,
                    "video_s2": embedding_s2,
                }
            )
        return index[: self.len]
