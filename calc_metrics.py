import argparse
import json
from pathlib import Path

import soundfile as sf
import torchaudio
from tqdm import tqdm

from src.metrics.pesq import PESQMetric
from src.metrics.sdr import SDRiMetric
from src.metrics.si_snri import SI_SNRIMetric
from src.metrics.stoi import STOIPITMetric


def load_audio(path, sr=16000):
    audio_tensor, sr = torchaudio.load(path)
    audio_tensor = audio_tensor[0:1, :]  # remove all channels but the first
    target_sr = sr
    if sr != target_sr:
        audio_tensor = torchaudio.functional.resample(audio_tensor, sr, target_sr)
    return audio_tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth_dir", required=True)
    parser.add_argument("--s1_dir", required=True)
    parser.add_argument("--s2_dir", required=True)
    args = parser.parse_args()
    target_dir = Path(args.truth_dir) / "audio"
    pred_s1_dir = Path(args.s1_dir)
    pred_s2_dir = Path(args.s2_dir)

    mix_target = target_dir / "mix"
    s1_target = target_dir / "s1"
    s2_target = target_dir / "s2"

    metrics_obj = {
        "pesq": PESQMetric(),
        "stoi": STOIPITMetric(),
        "si_snri": SI_SNRIMetric(),
        "sdri": SDRiMetric(),
    }
    metrics_val = {metric: 0.0 for metric in metrics_obj.keys()}
    N = 0.0
    for audio_path in tqdm(list(mix_target.iterdir())):
        N += 1
        filename = audio_path.name
        emb_name = filename.split("_")
        emb_name[1] = emb_name[1].split(".")[0]
        target_s1_path = s1_target / filename
        target_s2_path = s2_target / filename

        mix_audio = load_audio(audio_path)

        target_s1_audio = load_audio(target_s1_path)
        target_s2_audio = load_audio(target_s2_path)

        target_s1_path = pred_s1_dir / filename
        target_s2_path = pred_s2_dir / filename

        pred_s1_audio = load_audio(target_s1_path)
        pred_s2_audio = load_audio(target_s1_path)
        print(
            mix_audio.shape,
            target_s1_audio.shape,
            target_s2_audio.shape,
            pred_s1_audio.shape,
            pred_s2_audio.shape,
        )
        for metric, m_obj in metrics_obj.items():
            value = m_obj(
                s1=target_s1_audio,
                s2=target_s2_audio,
                est_s1=pred_s1_audio,
                est_s2=pred_s2_audio,
                mix=mix_audio,
            )
            metrics_val[metric] += value
    for metric, value in metrics_val.items():
        print(f"{metric}: {value/N}")


if __name__ == "__main__":
    main()
