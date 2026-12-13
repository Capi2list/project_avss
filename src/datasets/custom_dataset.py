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


class CustomDataset(BaseDataset):
    """
    url - the downloadble link to AVSS dataset
    emb_dir - path to precalculated (if the folder not empty, it's implied that the embeddings are precalculated)
    visual_encoder - 0_o
    """

    def __init__(
        self, visual_encoder, data_dir, emb_dir=None, url=None, *args, **kwargs
    ):
        if data_dir is None:
            raise ValueError("Need CustomDataset path.")
        if emb_dir is None:
            emb_dir = ROOT_PATH / "data" / "video_emb"
            emb_dir.mkdir(exist_ok=True, parents=True)
        self.url = url
        self._data_dir = Path(data_dir).expanduser()
        self._emb_dir = Path(emb_dir).expanduser()
        self.visual_encoder = visual_encoder
        self.precalculated_emb = any(self._emb_dir.iterdir())
        if not any(self._data_dir.iterdir()):
            self._load_dataset()
        self.has_ground_truth = True
        if not os.path.isdir(self._data_dir / "audio" / "s1"):
            self.has_ground_truth = False
        index = self._create_index()
        
        super().__init__(index, *args, **kwargs, has_ground_truth=self.has_ground_truth)

    def _load_dataset(self):
        assert self.url is not None

        arch_path = self._data_dir / "dataset.zip"
        print("Loading dataset")
        wget.download(self.url, str(arch_path))
        shutil.unpack_archive(str(arch_path), str(self._data_dir))
        arch_path.unlink()

    def _create_index(self):
        index = []
        audio_dir = self._data_dir / "audio"
        mouth_dir = self._data_dir / "mouths"
        mix_dir = audio_dir / "mix"
        if self.has_ground_truth:
            s1_dir = audio_dir / "s1"
            s2_dir = audio_dir / "s2"

        for audio_path in tqdm(list(mix_dir.iterdir())):
            filename = audio_path.name
            if self.has_ground_truth:
                s1_path = s1_dir / filename
                s2_path = s2_dir / filename
                s1_path = str(s1_path.absolute().resolve())
                s2_path = str(s2_path.absolute().resolve())
            else:
                s1_path = None
                s2_path = None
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
                    "s1_path": s1_path,
                    "s2_path": s2_path,
                    "audio_len": audio_len,
                    "video_s1": embedding_s1,
                    "video_s2": embedding_s2,
                }
            )
        return index
