import numpy as np


def ed(real: np.ndarray, fake: np.ndarray) -> float:
    """Euclidean Distance averaged per sample and feature."""
    n_samples = real.shape[0]
    n_series = real.shape[2]
    distances = []
    for i in range(n_samples):
        total = 0.0
        for j in range(n_series):
            total += np.linalg.norm(real[i, :, j] - fake[i, :, j])
        distances.append(total / n_series)
    return float(np.mean(distances))


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """DTW for multivariate series using L2 distance per timestep."""
    T, C = a.shape
    dp = np.full((T + 1, T + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, T + 1):
        for j in range(1, T + 1):
            cost = np.linalg.norm(a[i - 1] - b[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[T, T])


def dtw(real: np.ndarray, fake: np.ndarray, max_samples: int | None = 200) -> float:
    """Average DTW distance. Use max_samples to limit runtime."""
    n_samples = real.shape[0]
    if max_samples is not None:
        n_samples = min(n_samples, max_samples)
    distances = []
    for i in range(n_samples):
        distances.append(_dtw_distance(real[i], fake[i]))
    return float(np.mean(distances))
