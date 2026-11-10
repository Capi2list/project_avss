import json
import os
import shutil
from pathlib import Path

import torchaudio
import wget
from tqdm import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH


class AVSSDataset(BaseDataset):
    def __init__(self, part, url=None, data_dir=None, *args, **kwargs):
        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "datasets" / "dla_dataset"
            data_dir.mkdir(exist_ok=True, parents=True)
        self.url = url
        self.part = part
        self._data_dir = Path(data_dir)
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
        mix_dir = audio_dir / "mix"
        s1_dir = audio_dir / "s1"
        s2_dir = audio_dir / "s2"

        for audio_path in tqdm(list(mix_dir.iterdir())):
            filename = audio_path.name

            s1_path = s1_dir / filename
            s2_path = s2_dir / filename
            info = torchaudio.info(str(audio_path))
            audio_len = info.num_frames / info.sample_rate

            index.append(
                {
                    "mix_path": str(audio_path.absolute().resolve()),
                    "s1_path": str(s1_path.absolute().resolve()),
                    "s2_path": str(s2_path.absolute().resolve()),
                    "audio_len": audio_len,
                }
            )
        return index
