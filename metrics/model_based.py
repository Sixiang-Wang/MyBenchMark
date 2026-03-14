import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _train_test_split(real: np.ndarray, fake: np.ndarray, train_ratio: float = 0.8):
    n = real.shape[0]
    idx = np.random.permutation(n)
    train_idx = idx[: int(n * train_ratio)]
    test_idx = idx[int(n * train_ratio) :]

    r_train = real[train_idx]
    r_test = real[test_idx]
    f_train = fake[train_idx]
    f_test = fake[test_idx]
    return r_train, r_test, f_train, f_test


class Discriminator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, h = self.rnn(x)
        out = self.fc(h.squeeze(0))
        return out


class Predictor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, output_dim: int | None = None):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim or input_dim)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out)


@torch.no_grad()
def _accuracy(logits, labels):
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    return (preds.eq(labels).float().mean().item())


def discriminative_score(
    real: np.ndarray,
    fake: np.ndarray,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 128,
    hidden_dim: int | None = None,
    lr: float = 1e-3,
    verbose: bool = False,
) -> float:
    """Train a discriminator to classify real vs fake. Return |acc-0.5|."""
    r_train, r_test, f_train, f_test = _train_test_split(real, fake)

    x_train = np.concatenate([r_train, f_train], axis=0)
    y_train = np.concatenate([np.ones(len(r_train)), np.zeros(len(f_train))], axis=0)
    x_test = np.concatenate([r_test, f_test], axis=0)
    y_test = np.concatenate([np.ones(len(r_test)), np.zeros(len(f_test))], axis=0)

    x_train = torch.tensor(x_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
    x_test = torch.tensor(x_test, dtype=torch.float32).to(device)
    y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1).to(device)

    dataset = TensorDataset(x_train, y_train)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, drop_last=False)

    input_dim = x_train.shape[-1]
    if hidden_dim is None:
        hidden_dim = max(16, input_dim * 2)

    model = Discriminator(input_dim, hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        if verbose:
            avg_loss = epoch_loss / max(len(loader), 1)
            print(f"[DS] epoch {epoch + 1}/{epochs} loss={avg_loss:.6f}")

    model.eval()
    acc = _accuracy(model(x_test), y_test)
    return float(abs(0.5 - acc))


def predictive_score(
    real: np.ndarray,
    fake: np.ndarray,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 128,
    hidden_dim: int | None = None,
    lr: float = 1e-3,
    verbose: bool = False,
) -> dict[str, float]:
    """Train one-step predictor on fake, test on real (MAE/RMSE + normalized)."""
    if real.shape[1] < 3:
        return {
            "PS_MAE": float("nan"),
            "PS_RMSE": float("nan"),
            "PS_NRMSE": float("nan"),
        }

    x_train = torch.tensor(fake[:, :-1, :], dtype=torch.float32)
    y_train = torch.tensor(fake[:, 1:, :], dtype=torch.float32)

    x_test = torch.tensor(real[:, :-1, :], dtype=torch.float32).to(device)
    y_test = torch.tensor(real[:, 1:, :], dtype=torch.float32).to(device)

    dataset = TensorDataset(x_train, y_train)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, drop_last=False)

    input_dim = x_train.shape[-1]
    if hidden_dim is None:
        hidden_dim = max(16, input_dim * 2)

    model = Predictor(input_dim, hidden_dim, output_dim=input_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            preds = model(xb)
            preds_use = preds[:, 1:, :]
            yb_use = yb[:, 1:, :]
            loss = loss_fn(preds_use, yb_use)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        if verbose:
            avg_loss = epoch_loss / max(len(loader), 1)
            print(f"[PS] epoch {epoch + 1}/{epochs} loss={avg_loss:.6f}")

    model.eval()
    with torch.no_grad():
        preds = model(x_test)
        preds_use = preds[:, 1:, :]
        y_use = y_test[:, 1:, :]
        if y_use.numel() == 0:
            return {
                "PS_MAE": float("nan"),
                "PS_RMSE": float("nan"),
                "PS_NRMSE": float("nan"),
            }
        err = preds_use - y_use
        mae = torch.mean(torch.abs(err)).item()
        rmse = torch.sqrt(torch.mean(err**2)).item()
        denom_nrmse = torch.sqrt(torch.mean(y_use**2)).item()

    eps = 1e-8
    nrmse = float(rmse / (denom_nrmse + eps))
    return {
        "PS_MAE": float(mae),
        "PS_RMSE": float(rmse),
        "PS_NRMSE": nrmse,
    }


def augmentative_score(
    real: np.ndarray,
    fake: np.ndarray,
    test: np.ndarray,
    device: torch.device,
    augmentative_ratio: float = 0.2,
    epochs: int = 10,
    batch_size: int = 128,
    hidden_dim: int | None = None,
    lr: float = 1e-3,
    verbose: bool = False,
) -> dict[str, float]:
    """Train predictor on small real vs mixed (real+fake), evaluate on test (MAE)."""
    if real.shape[1] < 3 or test.shape[1] < 3:
        return {
            "baseline_mae": float("nan"),
            "augmented_mae": float("nan"),
            "improvement": float("nan"),
        }
    if real.shape[1:] != fake.shape[1:] or real.shape[1:] != test.shape[1:]:
        raise ValueError("real/fake/test must share the same (T, D) shape")
    if not (0 < augmentative_ratio <= 1):
        raise ValueError("augmentative_ratio must be in (0, 1]")

    n_real = real.shape[0]
    if n_real == 0 or fake.shape[0] == 0 or test.shape[0] == 0:
        return {
            "baseline_mae": float("nan"),
            "augmented_mae": float("nan"),
            "improvement": float("nan"),
        }

    n_subset = max(1, int(n_real * augmentative_ratio))
    perm = np.random.permutation(n_real)
    real_subset = real[perm[:n_subset]]

    mixed_train = np.concatenate([real_subset, fake], axis=0)
    mixed_train = mixed_train[np.random.permutation(len(mixed_train))]

    def _train_predictor(train_data: np.ndarray, tag: str) -> Predictor:
        x_train = torch.tensor(train_data[:, :-1, :], dtype=torch.float32)
        y_train = torch.tensor(train_data[:, 1:, :], dtype=torch.float32)
        dataset = TensorDataset(x_train, y_train)
        loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, drop_last=False)

        input_dim = x_train.shape[-1]
        h_dim = hidden_dim if hidden_dim is not None else max(16, input_dim * 2)
        model = Predictor(input_dim, h_dim, output_dim=input_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.L1Loss()

        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                opt.zero_grad()
                preds = model(xb)
                preds_use = preds[:, 1:, :]
                yb_use = yb[:, 1:, :]
                loss = loss_fn(preds_use, yb_use)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
            if verbose:
                avg_loss = epoch_loss / max(len(loader), 1)
                print(f"[AS-{tag}] epoch {epoch + 1}/{epochs} loss={avg_loss:.6f}")
        return model

    def _evaluate_mae(model: Predictor, eval_data: np.ndarray) -> float:
        x_eval = torch.tensor(eval_data[:, :-1, :], dtype=torch.float32).to(device)
        y_eval = torch.tensor(eval_data[:, 1:, :], dtype=torch.float32).to(device)
        with torch.no_grad():
            preds = model(x_eval)
            preds_use = preds[:, 1:, :]
            y_use = y_eval[:, 1:, :]
            if y_use.numel() == 0:
                return float("nan")
            mae = torch.mean(torch.abs(preds_use - y_use)).item()
        return float(mae)

    baseline_model = _train_predictor(real_subset, "base")
    score_baseline = _evaluate_mae(baseline_model, test)

    augmented_model = _train_predictor(mixed_train, "augmented")
    score_augmented = _evaluate_mae(augmented_model, test)

    eps = 1e-8
    improvement = (score_baseline - score_augmented) / (score_baseline + eps)
    return {
        "baseline_mae": float(score_baseline),
        "augmented_mae": float(score_augmented),
        "improvement": float(improvement),
    }
