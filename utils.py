import json
import os
import numpy as np
import torch


def ensure_dir(path: str) -> None:
    dir_path = path if os.path.isdir(path) else os.path.dirname(path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)


def save_json(data: dict, path: str) -> None:
    ensure_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def select_device(use_cuda: bool | None = None, cuda_device: int = 0):
    if use_cuda is None:
        use_cuda = torch.cuda.is_available()
    if use_cuda and torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            return torch.device("cuda", cuda_device)
        return torch.device("cuda", 0)
    return torch.device("cpu")
