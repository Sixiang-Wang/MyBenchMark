import os
import numpy as np
import matplotlib.pyplot as plt

try:
    import seaborn as sns
except Exception:  # pragma: no cover
    sns = None

try:
    from sklearn.manifold import TSNE
except Exception:  # pragma: no cover
    TSNE = None

from ..utils import ensure_dir


def visualize_tsne(
    real: np.ndarray,
    fake: np.ndarray,
    out_dir: str | None,
    name: str,
    sample_num: int = 1000,
    show: bool = False,
) -> str:
    if TSNE is None:
        raise ImportError("scikit-learn is required for t-SNE visualization")
    if real.shape != fake.shape:
        raise ValueError("real and fake must have the same shape")

    sample_num = min(sample_num, len(real))
    idx = np.random.permutation(len(real))[:sample_num]
    real = real[idx]
    fake = fake[idx]

    prep_real = np.mean(real, axis=1)
    prep_fake = np.mean(fake, axis=1)
    data = np.concatenate([prep_real, prep_fake], axis=0)

    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
    emb = tsne.fit_transform(data)

    colors = ["C0"] * sample_num + ["C1"] * sample_num
    fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    ax.scatter(emb[:sample_num, 0], emb[:sample_num, 1], c=colors[:sample_num], alpha=0.5, label="Real", s=6)
    ax.scatter(emb[sample_num:, 0], emb[sample_num:, 1], c=colors[sample_num:], alpha=0.5, label="Fake", s=6)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for pos in ["top", "bottom", "left", "right"]:
        ax.spines[pos].set_visible(False)

    out_path = ""
    if out_dir:
        out_path = os.path.join(out_dir, f"tsne_{name}.png")
        ensure_dir(out_path)
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def visualize_distribution(
    real: np.ndarray,
    fake: np.ndarray,
    out_dir: str | None,
    name: str,
    sample_num: int = 1000,
    show: bool = False,
) -> str:
    if sns is None:
        raise ImportError("seaborn is required for distribution visualization")
    if real.shape != fake.shape:
        raise ValueError("real and fake must have the same shape")

    sample_num = min(sample_num, len(real))
    idx = np.random.permutation(len(real))[:sample_num]
    real = real[idx]
    fake = fake[idx]

    prep_real = np.mean(real, axis=1)
    prep_fake = np.mean(fake, axis=1)

    fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    sns.kdeplot(prep_real.flatten(), color="C0", linewidth=2, label="Real", ax=ax)
    sns.kdeplot(prep_fake.flatten(), color="C1", linewidth=2, linestyle="--", label="Fake", ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    for pos in ["top", "right"]:
        ax.spines[pos].set_visible(False)

    out_path = ""
    if out_dir:
        out_path = os.path.join(out_dir, f"distribution_{name}.png")
        ensure_dir(out_path)
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_correlation_heatmaps(
    corr_real: np.ndarray,
    corr_fake: np.ndarray,
    out_dir: str | None,
    name: str,
    show: bool = False,
) -> str:
    if sns is None:
        raise ImportError("seaborn is required for correlation heatmaps")
    if corr_real.shape != corr_fake.shape:
        raise ValueError("corr_real and corr_fake must have the same shape")

    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    sns.heatmap(
        corr_real,
        ax=axes[0],
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".4f",
        cbar=False,
        square=True,
    )
    axes[0].set_title("真实数据相关矩阵")

    sns.heatmap(
        corr_fake,
        ax=axes[1],
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".4f",
        cbar=True,
        square=True,
    )
    axes[1].set_title("生成数据相关矩阵")

    out_path = ""
    if out_dir:
        out_path = os.path.join(out_dir, f"corr_heatmap_{name}.png")
        ensure_dir(out_path)
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path