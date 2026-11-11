import numpy as np
import torch
from pathlib import Path

def load_mouth_file(file_path):
    "Load mouth data from .npz"
    with np.load(Path(file_path)) as data:
        data = data['data']
    return torch.from_numpy(data)

@torch.no_grad()
def get_visual_embeddings(file_path, encoder, batch_size = 32):
    "Extract embeddings for one .npz file; Use just for inference or embedding precalc"
    data = load_mouth_file(file_path)
    device = next(encoder.parameters()).device
    total_frames = data.shape[0]
    embeddings = []
    encoder.eval()
    for i in range(0, total_frames, batch_size):
        border = min(i + batch_size, total_frames)
        left = max(0, i - 2) #for enough frames context
        right = min(total_frames, border + 2)
        inp = data[left:right].unsqueeze(0).to(device)
        feature = encoder(inp)[0, i - left: border - left]
        embeddings.append(feature.cpu())
    return torch.cat(embeddings, dim = 0)
