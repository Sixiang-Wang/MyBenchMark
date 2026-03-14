import numpy as np


def _flatten_time_feature(x: np.ndarray) -> np.ndarray:
    # (N, T, C) -> (N*T, C)
    return x.reshape(-1, x.shape[-1])


def mdd(real: np.ndarray, fake: np.ndarray, bins: int = 50) -> float:
    """Marginal Distribution Difference (avg L1 distance of per-feature histograms)."""
    real_f = _flatten_time_feature(real)
    fake_f = _flatten_time_feature(fake)
    diffs = []
    for i in range(real_f.shape[1]):
        r = real_f[:, i]
        f = fake_f[:, i]
        min_v = min(r.min(), f.min())
        max_v = max(r.max(), f.max())
        if min_v == max_v:
            diffs.append(0.0)
            continue
        r_hist, _ = np.histogram(r, bins=bins, range=(min_v, max_v), density=True)
        f_hist, _ = np.histogram(f, bins=bins, range=(min_v, max_v), density=True)
        diffs.append(np.mean(np.abs(r_hist - f_hist)))
    return float(np.mean(diffs))


def _acf_1d(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - np.mean(x)
    denom = np.var(x) + 1e-8
    acf = []
    for lag in range(1, max_lag + 1):
        v = np.mean(x[:-lag] * x[lag:]) / denom
        acf.append(v)
    return np.array(acf)


def acd(real: np.ndarray, fake: np.ndarray, max_lag: int = 64) -> float:
    """AutoCorrelation Difference (avg L2 diff across features)."""
    T = real.shape[1]
    max_lag = min(max_lag, T - 1) if T > 1 else 1
    diffs = []
    for i in range(real.shape[2]):
        r = real[:, :, i].reshape(-1)
        f = fake[:, :, i].reshape(-1)
        r_acf = _acf_1d(r, max_lag)
        f_acf = _acf_1d(f, max_lag)
        diffs.append(np.linalg.norm(r_acf - f_acf))
    return float(np.mean(diffs))


def _skew(x: np.ndarray) -> float:
    m = np.mean(x)
    s = np.std(x) + 1e-8
    return float(np.mean(((x - m) / s) ** 3))


def sd(real: np.ndarray, fake: np.ndarray) -> float:
    """Skewness Difference."""
    r = _flatten_time_feature(real)
    f = _flatten_time_feature(fake)
    diffs = []
    for i in range(r.shape[1]):
        diffs.append(abs(_skew(r[:, i]) - _skew(f[:, i])))
    return float(np.mean(diffs))


def _kurtosis(x: np.ndarray) -> float:
    m = np.mean(x)
    s = np.std(x) + 1e-8
    return float(np.mean(((x - m) / s) ** 4) - 3.0)


def kd(real: np.ndarray, fake: np.ndarray) -> float:
    """Kurtosis Difference."""
    r = _flatten_time_feature(real)
    f = _flatten_time_feature(fake)
    diffs = []
    for i in range(r.shape[1]):
        diffs.append(abs(_kurtosis(r[:, i]) - _kurtosis(f[:, i])))
    return float(np.mean(diffs))


def cross_correlation_discrepancy(
    real_data: np.ndarray,
    fake_data: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    计算特征间相关性差异（CCD）。

    返回：(ccd_score, corr_real, corr_fake)
    """
    if real_data.ndim != 3 or fake_data.ndim != 3:
        raise ValueError("real_data and fake_data must be 3D arrays with shape (N, T, D)")
    if real_data.shape[2] != fake_data.shape[2]:
        raise ValueError("real_data and fake_data must share the same feature dimension D")
    if real_data.shape[0] == 0 or fake_data.shape[0] == 0:
        raise ValueError("real_data and fake_data must be non-empty")

    # 1) 展平为 (N*T, D)
    real_flat = _flatten_time_feature(real_data)
    fake_flat = _flatten_time_feature(fake_data)

    # 2) 计算相关矩阵 (D, D)
    corr_real = np.corrcoef(real_flat, rowvar=False)
    corr_fake = np.corrcoef(fake_flat, rowvar=False)

    # 3) NaN 安全处理（方差为 0 的特征）
    corr_real = np.nan_to_num(corr_real, nan=0.0)
    corr_fake = np.nan_to_num(corr_fake, nan=0.0)

    # 4) MAE 差异
    ccd_score = float(np.mean(np.abs(corr_real - corr_fake)))
    return ccd_score, corr_real, corr_fake
