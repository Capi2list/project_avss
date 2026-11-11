import torch
import numpy as np
from pathlib import Path
import hydra
from hydra.utils import to_absolute_path, instantiate
from src.utils.visual_embeddings import  get_visual_embeddings


@hydra.main(
    config_path="src/configs/",
    config_name="example/extract_visual_embeddings_example",
)
def main(cfg):
    cfg = cfg.example
    device = cfg.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = instantiate(cfg.model,
                          checkpoint_path=to_absolute_path(cfg.model.checkpoint_path),
                          code_repo_path = to_absolute_path(cfg.model.code_repo_path)).to(device)
    embeddings = get_visual_embeddings(to_absolute_path(cfg.npz_file_path), encoder, batch_size=cfg.batch_size)
    print(embeddings.shape)
    print(embeddings[0])

if __name__ == "__main__":
    main()