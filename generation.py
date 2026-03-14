from __future__ import annotations

import importlib
import os
import sys
import numpy as np


def _add_model_src_to_path(model_name: str) -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if model_name == "timeVAE":
        model_src = os.path.join(base_dir, "model", "timeVAE-main", "src")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if model_src not in sys.path:
        sys.path.insert(0, model_src)
    return model_src


def generate_data(
    model_name: str,
    train_data: np.ndarray,
    dataset_name: str,
    config: dict | None = None,
) -> np.ndarray:
    config = config or {}

    defaults = {
        "timeVAE": {
            "vae_type": "timeVAE",
            "max_epochs": 1000,
            "save_dir": None,
            "verbose": 1,
        }
    }
    model_cfg = defaults.get(model_name, {}).copy()
    model_cfg.update(config)

    if model_name == "timeVAE":
        _add_model_src_to_path(model_name)
        vae_pipeline = importlib.import_module("vae_pipeline")
        run_vae_pipeline_with_data = vae_pipeline.run_vae_pipeline_with_data

        vae_type = model_cfg.get("vae_type", "timeVAE")
        max_epochs = int(model_cfg.get("max_epochs", 1000))
        save_dir = model_cfg.get("save_dir")

        gen = run_vae_pipeline_with_data(
            train_data=train_data,
            dataset_name=dataset_name,
            vae_type=vae_type,
            scaled=True,
            max_epochs=max_epochs,
            model_save_dir=save_dir,
            verbose=model_cfg.get("verbose", 1),
        )
        return gen

    raise ValueError(f"Unsupported model: {model_name}")