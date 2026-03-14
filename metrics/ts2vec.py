from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def initialize_ts2vec(x_train: np.ndarray, device: torch.device, config: dict | None = None, verbose: bool = False):
    cfg = {
        "batch_size": 16,
        "lr": 1e-3,
        "output_dims": 128,
        "hidden_dims": 64,
        "depth": 5,
        "max_train_length": 3000,
        "n_iters": 200,
        "temperature": 0.2,
    }
    if config:
        cfg.update(config)

    model = TS2Vec(
        input_dims=x_train.shape[-1],
        output_dims=cfg["output_dims"],
        hidden_dims=cfg["hidden_dims"],
        depth=cfg["depth"],
        device=device,
        lr=cfg["lr"],
        batch_size=cfg["batch_size"],
        max_train_length=cfg["max_train_length"],
        temperature=cfg["temperature"],
    )
    model.fit(x_train, n_iters=cfg["n_iters"], verbose=verbose)
    return model


def calculate_fid(act1: np.ndarray, act2: np.ndarray) -> float:
    try:
        from scipy.linalg import sqrtm
    except Exception as exc:  # pragma: no cover
        raise ImportError("scipy is required for C-FID calculation") from exc

    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(fid)


def cfid(real: np.ndarray, fake: np.ndarray, device: torch.device, config: dict | None = None, verbose: bool = False) -> float:
    x_train = np.transpose(real, (0, 2, 1))
    model = initialize_ts2vec(x_train, device, config=config, verbose=verbose)
    real_repr = model.encode(np.transpose(real, (0, 2, 1)), encoding_window="full_series")
    fake_repr = model.encode(np.transpose(fake, (0, 2, 1)), encoding_window="full_series")
    return calculate_fid(real_repr, fake_repr)


class TS2Vec:
    def __init__(
        self,
        input_dims: int,
        output_dims: int = 128,
        hidden_dims: int = 64,
        depth: int = 5,
        device: torch.device | str = "cpu",
        lr: float = 1e-3,
        batch_size: int = 16,
        max_train_length: int | None = None,
        temperature: float = 0.2,
    ):
        self.device = torch.device(device)
        self.lr = lr
        self.batch_size = batch_size
        self.max_train_length = max_train_length
        self.temperature = temperature

        self.encoder = _TSEncoder(
            input_dims=input_dims,
            output_dims=output_dims,
            hidden_dims=hidden_dims,
            depth=depth,
        ).to(self.device)

    def fit(self, train_data: np.ndarray, n_iters: int = 600, verbose: bool = False):
        assert train_data.ndim == 3
        data = train_data
        if self.max_train_length is not None and data.shape[1] > self.max_train_length:
            data = _split_long_series(data, self.max_train_length)

        dataset = TensorDataset(torch.from_numpy(data).to(torch.float32))
        loader = DataLoader(dataset, batch_size=min(self.batch_size, len(dataset)), shuffle=True, drop_last=True)

        optimizer = torch.optim.AdamW(self.encoder.parameters(), lr=self.lr)

        iters = 0
        while iters < n_iters:
            for (x,) in loader:
                if iters >= n_iters:
                    break
                x = x.to(self.device)
                z1, z2 = _two_crops(x)
                h1 = self.encoder(z1)
                h2 = self.encoder(z2)
                h1 = h1.mean(dim=1)
                h2 = h2.mean(dim=1)

                loss = _nt_xent(h1, h2, self.temperature)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if verbose and iters % 50 == 0:
                    print(f"[TS2Vec] iter {iters}: loss={loss.item():.4f}")
                iters += 1

        return self

    @torch.no_grad()
    def encode(self, data: np.ndarray, encoding_window: str | None = "full_series") -> np.ndarray:
        assert data.ndim == 3
        dataset = TensorDataset(torch.from_numpy(data).to(torch.float32))
        loader = DataLoader(dataset, batch_size=self.batch_size)
        self.encoder.eval()
        outs = []
        for (x,) in loader:
            x = x.to(self.device)
            h = self.encoder(x)
            if encoding_window == "full_series":
                h = h.mean(dim=1)
            outs.append(h.cpu())
        return torch.cat(outs, dim=0).numpy()


class _TSEncoder(nn.Module):
    def __init__(self, input_dims: int, output_dims: int, hidden_dims: int, depth: int):
        super().__init__()
        self.input_fc = nn.Linear(input_dims, hidden_dims)
        layers = []
        dilation = 1
        in_ch = hidden_dims
        for _ in range(depth - 1):
            layers.append(nn.Conv1d(in_ch, hidden_dims, kernel_size=3, padding=dilation, dilation=dilation))
            layers.append(nn.ReLU())
            in_ch = hidden_dims
            dilation *= 2
        layers.append(nn.Conv1d(in_ch, output_dims, kernel_size=3, padding=dilation, dilation=dilation))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_fc(x)
        x = x.transpose(1, 2)
        x = self.net(x)
        x = x.transpose(1, 2)
        return x


def _split_long_series(x: np.ndarray, max_len: int) -> np.ndarray:
    n, t, c = x.shape
    sections = t // max_len
    if sections < 2:
        return x
    return np.concatenate([x[:, i * max_len : (i + 1) * max_len, :] for i in range(sections)], axis=0)


def _two_crops(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, _ = x.shape
    if t <= 1:
        return x, x
    crop_len = max(2, min(t, int(t * 0.5)))
    left = torch.randint(0, t - crop_len + 1, (1,)).item()
    right = left + crop_len
    offset = torch.randint(0, t - crop_len + 1, (1,)).item()
    x1 = x[:, left:right]
    x2 = x[:, offset : offset + crop_len]
    return x1, x2


def _nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    z1 = nn.functional.normalize(z1, dim=1)
    z2 = nn.functional.normalize(z2, dim=1)
    logits = (z1 @ z2.T) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    loss1 = nn.functional.cross_entropy(logits, labels)
    loss2 = nn.functional.cross_entropy(logits.T, labels)
    return (loss1 + loss2) * 0.5