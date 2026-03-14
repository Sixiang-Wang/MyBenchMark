from __future__ import annotations

from dataclasses import dataclass
import argparse
import os
import yaml
import numpy as np
import torch

from .preprocess import preprocess_data, normalize_pair
from .generation import generate_data
from .utils import to_numpy, select_device, save_json
from .metrics import (
    mdd,
    acd,
    sd,
    kd,
    cross_correlation_discrepancy,
    ed,
    dtw,
    discriminative_score,
    predictive_score,
    augmentative_score,
    visualize_tsne,
    visualize_distribution,
    plot_correlation_heatmaps,
    cfid,
)


@dataclass
class BenchmarkConfig:
    input_data_path: str
    seq_length: int | None = None
    valid_ratio: float = 0.1
    do_normalization: bool = True
    dataset_name: str = "dataset"
    output_dir: str | None = None
    skip_columns: list[int] | None = None
    has_header: bool | None = None
    model_name: str = "timeVAE"
    model_config: dict | None = None
    gen_output_path: str | None = None
    methods: list[str] | None = None
    use_cuda: bool | None = None
    cuda_device: int = 0
    ds_epochs: int = 15
    ps_epochs: int = 50
    as_epochs: int = 50
    batch_size: int = 128
    hidden_dim: int | None = None
    lr: float = 1e-3
    acf_max_lag: int = 64
    mdd_bins: int = 50
    dtw_max_samples: int | None = 200
    cfid_iters: int = 600
    normalization: str | None = "log_minmax"
    viz_path: str | None = None
    viz_name: str = "benchmark"
    viz_sample: int = 1000
    viz_show: bool = False
    save_path: str | None = None
    verbose_train: bool = False


DEFAULT_METHODS = ["DS", "PS", "AS", "MDD", "ACD", "SD", "KD", "CCD", "ED", "DTW", "CFID", "TSNE", "DIST"]


def _validate(real: np.ndarray, fake: np.ndarray) -> None:
    if real.ndim != 3 or fake.ndim != 3:
        raise ValueError("real and fake must be 3D arrays with shape (N, T, C)")
    if real.shape != fake.shape:
        raise ValueError(f"shape mismatch: real={real.shape}, fake={fake.shape}")
    if real.shape[0] == 0:
        raise ValueError("empty inputs are not supported")


def evaluate(real, fake, config: BenchmarkConfig, real_ps=None) -> dict:
    methods = config.methods or DEFAULT_METHODS

    real_np = to_numpy(real)
    fake_np = to_numpy(fake)
    _validate(real_np, fake_np)

    real_ps_np = to_numpy(real_ps) if real_ps is not None else None
    if real_ps_np is not None and real_ps_np.ndim != 3:
        raise ValueError("real_ps must be a 3D array with shape (N, T, C)")

    device = select_device(config.use_cuda, config.cuda_device)

    real_norm, fake_norm = real_np, fake_np
    real_ps_norm = real_ps_np

    results: dict[str, float | str] = {}

    if "DS" in methods:
        results["DS"] = discriminative_score(
            real_norm,
            fake_norm,
            device=device,
            epochs=config.ds_epochs,
            batch_size=config.batch_size,
            hidden_dim=config.hidden_dim,
            lr=config.lr,
            verbose=config.verbose_train,
        )

    if "PS" in methods:
        results.update(
            predictive_score(
            real_ps_norm if real_ps_norm is not None else real_norm,
            fake_norm,
            device=device,
            epochs=config.ps_epochs,
            batch_size=config.batch_size,
            hidden_dim=config.hidden_dim,
            lr=config.lr,
            verbose=config.verbose_train,
            )
        )

    if "AS" in methods:
        as_result = augmentative_score(
            real_norm,
            fake_norm,
            real_ps_norm if real_ps_norm is not None else real_norm,
            device=device,
            augmentative_ratio=0.1,
            epochs=config.as_epochs,
            batch_size=config.batch_size,
            hidden_dim=config.hidden_dim,
            lr=config.lr,
            verbose=config.verbose_train,
        )
        results.update(
            {
                "AS_baseline_mae": as_result["baseline_mae"],
                "AS_augmented_mae": as_result["augmented_mae"],
                "AS_improvement": as_result["improvement"],
            }
        )

    if "MDD" in methods:
        results["MDD"] = mdd(real_np, fake_np, bins=config.mdd_bins)

    if "ACD" in methods:
        results["ACD"] = acd(real_np, fake_np, max_lag=config.acf_max_lag)

    if "SD" in methods:
        results["SD"] = sd(real_np, fake_np)

    if "KD" in methods:
        results["KD"] = kd(real_np, fake_np)

    if "CCD" in methods:
        ccd_score, corr_real, corr_fake = cross_correlation_discrepancy(real_np, fake_np)
        results["CCD"] = ccd_score
        if config.viz_path or config.viz_show:
            results["CCD_HEATMAP"] = plot_correlation_heatmaps(
                corr_real,
                corr_fake,
                config.viz_path,
                config.viz_name,
                show=config.viz_show,
            )

    if "ED" in methods:
        results["ED"] = ed(real_norm, fake_norm)

    if "DTW" in methods:
        results["DTW"] = dtw(real_norm, fake_norm, max_samples=config.dtw_max_samples)

    if "CFID" in methods:
        cfid_cfg = {"n_iters": config.cfid_iters}
        results["CFID"] = cfid(real_norm, fake_norm, device=device, config=cfid_cfg, verbose=config.verbose_train)

    if "TSNE" in methods and (config.viz_path or config.viz_show):
        results["TSNE"] = visualize_tsne(
            real_norm,
            fake_norm,
            config.viz_path,
            config.viz_name,
            config.viz_sample,
            show=config.viz_show,
        )

    if "DIST" in methods and (config.viz_path or config.viz_show):
        results["DIST"] = visualize_distribution(
            real_np,
            fake_np,
            config.viz_path,
            config.viz_name,
            config.viz_sample,
            show=config.viz_show,
        )

    if config.save_path:
        save_json(results, config.save_path)

    return results


def _parse_args():
    parser = argparse.ArgumentParser(description="Run MyBenchMark with config.")
    return parser.parse_args()


def _load_config(path: str) -> BenchmarkConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})

    model_name = model_cfg.get("name", "timeVAE")
    gen_output_path = cfg.get("generation", {}).get("output_path")
    gen_cfg = cfg.get("generation", {})
    model_config = gen_cfg.get("model_config")
    eval_cfg = cfg.get("evaluation", {})
    viz_cfg = cfg.get("visualization", {})

    return BenchmarkConfig(
        input_data_path=data_cfg.get("input_path"),
        seq_length=data_cfg.get("seq_length"),
        valid_ratio=data_cfg.get("valid_ratio", 0.1),
        do_normalization=data_cfg.get("do_normalization", True),
        dataset_name=data_cfg.get("dataset_name", "dataset"),
        output_dir=data_cfg.get("output_dir"),
        skip_columns=data_cfg.get("skip_columns"),
        has_header=data_cfg.get("has_header"),
        model_name=model_name,
        model_config=model_config,
        gen_output_path=gen_output_path,
        methods=eval_cfg.get("methods"),
        use_cuda=eval_cfg.get("use_cuda"),
        cuda_device=eval_cfg.get("cuda_device", 0),
        ds_epochs=eval_cfg.get("ds_epochs", 50),
        ps_epochs=eval_cfg.get("ps_epochs", 100),
        as_epochs=eval_cfg.get("as_epochs", eval_cfg.get("ps_epochs", 100)),
        batch_size=eval_cfg.get("batch_size", 128),
        hidden_dim=eval_cfg.get("hidden_dim"),
        lr=eval_cfg.get("lr", 1e-3),
        acf_max_lag=eval_cfg.get("acf_max_lag", 64),
        mdd_bins=eval_cfg.get("mdd_bins", 50),
        dtw_max_samples=eval_cfg.get("dtw_max_samples", 200),
        cfid_iters=eval_cfg.get("cfid_iters", 600),
        normalization=eval_cfg.get("normalization", "log_minmax"),
        viz_path=viz_cfg.get("path"),
        viz_name=viz_cfg.get("name", "benchmark"),
        viz_sample=viz_cfg.get("sample", 1000),
        viz_show=viz_cfg.get("show", False),
        save_path=eval_cfg.get("save_path"),
        verbose_train=eval_cfg.get("verbose_train", False),
    )


def main():
    args = _parse_args()
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    cfg = _load_config(cfg_path)
    pack = preprocess_data(
        original_data_path=cfg.input_data_path,
        seq_length=cfg.seq_length,
        valid_ratio=cfg.valid_ratio,
        do_normalization=cfg.do_normalization,
        output_dir=cfg.output_dir,
        dataset_name=cfg.dataset_name,
        skip_columns=cfg.skip_columns,
        has_header=cfg.has_header,
    )
    train_data = pack["train_norm"] if cfg.do_normalization else pack["train_raw"]
    generated = generate_data(
        model_name=cfg.model_name,
        train_data=train_data,
        dataset_name=cfg.dataset_name,
        config=cfg.model_config,
    )

    if cfg.gen_output_path:
        os.makedirs(os.path.dirname(cfg.gen_output_path), exist_ok=True)
        np.savez_compressed(cfg.gen_output_path, data=generated)

    eval_real = pack["valid_norm"] if cfg.do_normalization else pack["valid_raw"]
    results = evaluate(train_data, generated, cfg, real_ps=eval_real)

    summary = {
        "train_shape": train_data.shape,
        "valid_shape": (pack["valid_norm"].shape if cfg.do_normalization else pack["valid_raw"].shape),
        "generated_shape": generated.shape,
        "seq_length": pack["seq_length"],
        "results": results,
    }
    for key, value in summary.items():
        if key != "results":
            print(f"{key}: {value}")
    for metric, value in results.items():
        print(f"{metric}: {value}")


if __name__ == "__main__":
    main()
