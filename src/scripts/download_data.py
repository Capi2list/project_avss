import argparse
import gzip
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

CHECKPOINTS = [
    "av_sepformer.pth",
    "convtasnet.pth",
    "lrw_resnet18_dctcn_video_boundary.pth",
    "rtfs_net_3_downsample_2.pth",
    "rtfs_net_4_downsample_2.pth",
    "rtfs_net_4_downsample_3.pth",
    "rtfs_net_4_downsample_4.pth",
    "rtfs_net_6_downsample_2.pth",
]


def download_checkpoint(name, dir="data/"):
    Path(dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = hf_hub_download(
        repo_id="capibucca/project_avss",
        filename=name,
        local_dir=dir,
    )
    return checkpoint_path


def download_all(dir="data/"):
    result = {}
    for checkpoint in CHECKPOINTS:
        path = download_checkpoint(checkpoint, dir)
        result[checkpoint] = path
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/")
    args = parser.parse_args()
    download_all(args.output_dir)
