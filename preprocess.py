from __future__ import annotations

import os
import pickle
import numpy as np
import pandas as pd

from .utils import ensure_dir


class LogMinMaxScaler:
    def __init__(self):
        self.mini = None
        self.range = None

    def fit(self, data: np.ndarray):
        data = np.log1p(data)
        self.mini = np.min(data, axis=(0, 1), keepdims=True)
        self.range = np.max(data, axis=(0, 1), keepdims=True) - self.mini
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        data = np.log1p(data)
        return (data - self.mini) / (self.range + 1e-8)

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        self.fit(data)
        return self.transform(data)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        x = data * self.range + self.mini
        return np.expm1(x)


def _auto_seq_length(x: np.ndarray, max_lag: int = 300, default_len: int = 128) -> int:
    if x.ndim != 2 or x.shape[0] < 10:
        return default_len
    t = x.shape[0]
    max_lag = min(max_lag, t - 1)
    ac_all = []
    for i in range(x.shape[1]):
        s = x[:, i] - np.mean(x[:, i])
        denom = np.var(s) + 1e-8
        ac = [1.0]
        for lag in range(1, max_lag + 1):
            ac.append(np.mean(s[:-lag] * s[lag:]) / denom)
        ac = np.array(ac)
        ac_all.append(ac)
    ac_mean = np.mean(np.stack(ac_all, axis=0), axis=0)
    lag = int(np.argmax(ac_mean[1:]) + 1)
    if lag <= 1:
        return default_len
    return lag


def _detect_block_length(x: np.ndarray, max_len: int = 300, min_score: float = 1.5) -> int | None:
    if x.ndim != 2 or x.shape[0] < 6:
        return None
    series = np.mean(x, axis=1)
    n = series.shape[0]
    max_len = min(max_len, n // 2)
    best_s = None
    best_score = 0.0
    for s in range(2, max_len + 1):
        k = n // s
        if k < 2:
            continue
        blocks = series[: k * s].reshape(k, s)
        block_means = blocks.mean(axis=1)
        block_medians = np.median(blocks, axis=1)
        between = np.var(block_means) + np.var(block_medians)
        within = np.mean(np.var(blocks, axis=1)) + 1e-8
        score = between / within
        if score > best_score:
            best_score = score
            best_s = s
    if best_s is not None and best_score >= min_score:
        return best_s
    return None


def _auto_seq_length_fake(x: np.ndarray, max_lag: int = 300, default_len: int = 128) -> int:
    block_len = _detect_block_length(x, max_len=max_lag)
    if block_len is not None:
        return block_len
    return _auto_seq_length(x, max_lag=max_lag, default_len=default_len)


def _sliding_window_view(data: np.ndarray, window_size: int, step: int = 1) -> np.ndarray:
    if data.ndim != 2:
        raise ValueError("Input data must be 2D (T, C)")
    t, c = data.shape
    if t < window_size:
        raise ValueError("window_size must be <= length of data")
    if step == 1:
        n = t - window_size + 1
        shape = (n, window_size, c)
        strides = (data.strides[0],) + data.strides
        return np.lib.stride_tricks.as_strided(data, shape=shape, strides=strides)
    if step <= 0:
        raise ValueError("step must be a positive integer")
    windows = [data[i : i + window_size] for i in range(0, t - window_size + 1, step)]
    return np.stack(windows, axis=0)


def _interpolate_nan(x: np.ndarray) -> np.ndarray:
    if not np.isnan(x).any():
        return x
    df = pd.DataFrame(x)
    df = df.interpolate(axis=0, limit_direction="both")
    return df.to_numpy()


def _detect_delimiter(sample: str) -> str:
    candidates = [",", ";", "\t", "|", " "]
    best = ","
    best_count = 0
    for delim in candidates:
        count = sample.count(delim)
        if count > best_count:
            best = delim
            best_count = count
    return best


def _apply_skip_columns(data, skip_columns: list[int] | None):
    if not skip_columns:
        return data
    cols = sorted(set(skip_columns))
    n_cols = data.shape[1]
    for c in cols:
        if c < 0 or c >= n_cols:
            raise ValueError(f"skip_columns index out of range: {c}")
    if isinstance(data, pd.DataFrame):
        data = data.drop(data.columns[cols], axis=1)
    else:
        data = np.delete(data, cols, axis=1)
    if data.shape[1] == 0:
        raise ValueError("all columns were skipped by skip_columns")
    return data


def load_data(
    path: str,
    skip_columns: list[int] | None = None,
    has_header: bool | None = None,
) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"path not found: {path}")
    _, ext = os.path.splitext(path)
    if ext in [".csv", ".txt"]:
        header = 0 if has_header is None or has_header else None
        df = None
        try:
            df = pd.read_csv(path, sep=None, engine="python", header=header)
        except Exception:
            df = None
        if df is None or df.shape[1] <= 1:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline()
            delim = _detect_delimiter(first_line)
            df = pd.read_csv(path, sep=delim, engine="python", header=header)
        if df.shape[0] == 0:
            df = pd.read_csv(path, sep=None, engine="python", header=header)
        data = df
    elif ext in [".pkl", ".pickle"]:
        with open(path, "rb") as f:
            data = pickle.load(f)
    elif ext in [".npy"]:
        data = np.load(path)
    else:
        raise ValueError(f"unsupported file extension: {ext}")
    data = _apply_skip_columns(data, skip_columns)
    if ext in [".csv", ".txt"]:
        data = data.apply(pd.to_numeric, errors="coerce")
        data = data.dropna(axis=1, how="all")
        data = data.dropna(axis=0, how="all")
        if data.shape[1] == 0:
            raise ValueError("no numeric columns found in csv")
    if isinstance(data, pd.DataFrame):
        data = data.to_numpy()
    data = np.asarray(data)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    return data


def preprocess_data(
    original_data_path: str,
    seq_length: int | None = None,
    valid_ratio: float = 0.1,
    do_normalization: bool = True,
    output_dir: str | None = None,
    dataset_name: str = "dataset",
    skip_columns: list[int] | None = None,
    has_header: bool | None = None,
):
    data = load_data(original_data_path, skip_columns=skip_columns, has_header=has_header)
    data = _interpolate_nan(data)

    if seq_length is None or seq_length <= 0 or seq_length > data.shape[0]:
        seq_length = _auto_seq_length(data)

    windows = _sliding_window_view(data, seq_length)
    idx = np.random.permutation(len(windows))
    windows = windows[idx]

    split = int(len(windows) * (1 - valid_ratio))
    train_raw = windows[:split]
    valid_raw = windows[split:]

    scaler = None
    if do_normalization:
        scaler = LogMinMaxScaler()
        train_norm = scaler.fit_transform(train_raw)
        valid_norm = scaler.transform(valid_raw)
    else:
        train_norm = train_raw
        valid_norm = valid_raw

    if output_dir:
        out_path = os.path.join(output_dir, dataset_name)
        ensure_dir(out_path + os.sep)
        with open(os.path.join(out_path, f"{dataset_name}_train_raw.pkl"), "wb") as f:
            pickle.dump(train_raw, f)
        with open(os.path.join(out_path, f"{dataset_name}_valid_raw.pkl"), "wb") as f:
            pickle.dump(valid_raw, f)
        with open(os.path.join(out_path, f"{dataset_name}_train_norm.pkl"), "wb") as f:
            pickle.dump(train_norm, f)
        with open(os.path.join(out_path, f"{dataset_name}_valid_norm.pkl"), "wb") as f:
            pickle.dump(valid_norm, f)

    return {
        "train_raw": train_raw,
        "valid_raw": valid_raw,
        "train_norm": train_norm,
        "valid_norm": valid_norm,
        "scaler": scaler,
        "seq_length": seq_length,
    }


def preprocess_pair(
    real_path: str,
    fake_path: str,
    seq_length: int | None = None,
    valid_ratio: float = 0.1,
    do_normalization: bool = True,
    output_dir: str | None = None,
    dataset_name: str = "dataset",
    has_header: bool | None = None,
):
    real = _interpolate_nan(load_data(real_path, has_header=has_header))
    fake = _interpolate_nan(load_data(fake_path, has_header=has_header))

    if seq_length is not None and seq_length > 0:
        s = seq_length
    else:
        s = _auto_seq_length_fake(fake)

    l = real.shape[0]
    n = fake.shape[0]
    matched = s is not None and s > 0 and n == (l - s + 1) * s
    oversized = s is not None and s > 0 and n > 2 * l and n % s == 0

    if matched:
        real_windows = _sliding_window_view(real, s, step=1)
        fake_windows = _sliding_window_view(fake, s, step=s)
    elif oversized:
        real_windows = _sliding_window_view(real, s, step=1)
        fake_windows = _sliding_window_view(fake, s, step=s)
        min_len = min(len(real_windows), len(fake_windows))
        real_windows = real_windows[:min_len]
        fake_windows = fake_windows[:min_len]
    else:
        if seq_length is None or seq_length <= 0:
            s = _auto_seq_length_fake(fake)
        real_windows = _sliding_window_view(real, s, step=1)
        fake_windows = _sliding_window_view(fake, s, step=1)

    def _split_and_norm(windows: np.ndarray):
        idx = np.random.permutation(len(windows))
        windows = windows[idx]
        split = int(len(windows) * (1 - valid_ratio))
        train_raw = windows[:split]
        valid_raw = windows[split:]
        if do_normalization:
            scaler = LogMinMaxScaler()
            train_norm = scaler.fit_transform(train_raw)
            valid_norm = scaler.transform(valid_raw)
        else:
            scaler = None
            train_norm = train_raw
            valid_norm = valid_raw
        return train_raw, valid_raw, train_norm, valid_norm, scaler

    real_pack = _split_and_norm(real_windows)
    fake_pack = _split_and_norm(fake_windows)

    if output_dir:
        real_dir = os.path.join(output_dir, f"{dataset_name}_real")
        fake_dir = os.path.join(output_dir, f"{dataset_name}_fake")
        ensure_dir(real_dir + os.sep)
        ensure_dir(fake_dir + os.sep)
        with open(os.path.join(real_dir, f"{dataset_name}_real_train_raw.pkl"), "wb") as f:
            pickle.dump(real_pack[0], f)
        with open(os.path.join(real_dir, f"{dataset_name}_real_valid_raw.pkl"), "wb") as f:
            pickle.dump(real_pack[1], f)
        with open(os.path.join(real_dir, f"{dataset_name}_real_train_norm.pkl"), "wb") as f:
            pickle.dump(real_pack[2], f)
        with open(os.path.join(real_dir, f"{dataset_name}_real_valid_norm.pkl"), "wb") as f:
            pickle.dump(real_pack[3], f)

        with open(os.path.join(fake_dir, f"{dataset_name}_fake_train_raw.pkl"), "wb") as f:
            pickle.dump(fake_pack[0], f)
        with open(os.path.join(fake_dir, f"{dataset_name}_fake_valid_raw.pkl"), "wb") as f:
            pickle.dump(fake_pack[1], f)
        with open(os.path.join(fake_dir, f"{dataset_name}_fake_train_norm.pkl"), "wb") as f:
            pickle.dump(fake_pack[2], f)
        with open(os.path.join(fake_dir, f"{dataset_name}_fake_valid_norm.pkl"), "wb") as f:
            pickle.dump(fake_pack[3], f)

    return {
        "real": {
            "train_raw": real_pack[0],
            "valid_raw": real_pack[1],
            "train_norm": real_pack[2],
            "valid_norm": real_pack[3],
            "scaler": real_pack[4],
        },
        "fake": {
            "train_raw": fake_pack[0],
            "valid_raw": fake_pack[1],
            "train_norm": fake_pack[2],
            "valid_norm": fake_pack[3],
            "scaler": fake_pack[4],
        },
        "seq_length": s,
        "matched_special": matched,
        "oversized_special": oversized,
    }


def normalize_pair(real: np.ndarray, fake: np.ndarray, method: str | None = "log_minmax"):
    if method is None:
        return real, fake, None
    if method != "log_minmax":
        raise ValueError(f"unsupported normalization method: {method}")
    scaler = LogMinMaxScaler()
    real_n = scaler.fit_transform(real)
    fake_n = scaler.transform(fake)
    return real_n, fake_n, scaler