import torch
import torch.nn as nn
import importlib #for import from installed repo
import json
from pathlib import Path
import sys

class VisualEncoder(nn.Module):
    "Torch module for visual encoder; imported model can be trained as fusion model part"

    def __init__(self, checkpoint_path, code_repo_path, config):
        super(VisualEncoder, self).__init__()
        checkpoint_path = Path(checkpoint_path).resolve()
        code_repo_path = Path(code_repo_path).resolve()
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        if not code_repo_path.exists():
            raise FileNotFoundError(code_repo_path)
        if not str(code_repo_path) in sys.path:
            sys.path.insert(0, str(code_repo_path))
        
        lip_module = importlib.import_module("lipreading.model")
        model_config = config.model
        self.mode = config.mode
        self.model = lip_module.Lipreading(**model_config)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=torch.device('cpu'), weights_only=True)['model_state_dict'])
        self.frontend3D = self.model.frontend3D
        self.trunk = self.model.trunk
        self.output_dim = self.model.backend_out
        self.eval()
        self.requires_grad_(self.mode)

    def train(self, mode = True):
        return super().train(mode if self.mode else False)

    def forward(self, inp):
        batch_size, frames_count, height, width = inp.shape
        #Augs from: lipreading/dataloaders.py
        y = (height - 88) // 2
        x = (width - 88) // 2
        inp = inp[:, :, y:y + 88, x: x + 88] #CenterCop((88,88))
        inp = inp.unsqueeze(1).float()
        inp = (inp / 255.0 - 0.421)/0.165 #Normalize(0.0, 255.0) ,Normalize(0.421, 0.165)
        out = self.frontend3D(inp)
        out = self.trunk(out.transpose(1,2).flatten(0,1))
        return out.reshape(batch_size, frames_count, self.output_dim) # [B,T,512]


