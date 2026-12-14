"""
Gradient SHAP per als models de transfer learning v3
(scratch, frozen_encoder, full_finetuning).

Carrega els checkpoints de models/transfer_influenza_a_transformer_*_v3_purged_rebuilt_best.pt
i les seqüències de data/processed/transfer_inputs/influenza_a_transfer_sequences_v3_purged_rebuilt.npz

Genera, per cada estratègia:
  results/shap_transfer/<strategy>/shap_values.npy     (N, 8, 9)
  results/shap_transfer/<strategy>/feature_importance.csv
  results/shap_transfer/<strategy>/temporal_importance.csv
  results/shap_transfer/<strategy>/beeswarm_features.png
  results/shap_transfer/<strategy>/beeswarm_timesteps.png
"""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch
import shap
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from epipred.deep_models import TransformerRegressor

# --- Configuració -----------------------------------------------------
STRATEGIES = ["scratch", "frozen_encoder", "full_finetuning"]
OUT_DIR = PROJECT / "results" / "shap_transfer"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCES_PATH = (
    PROJECT / "data" / "processed" / "transfer_inputs"
    / "influenza_a_transfer_sequences_v3_purged_rebuilt.npz"
)
METADATA_PATH = (
    PROJECT / "results" / "metrics"
    / "transfer_influenza_a_metadata_v3_purged_rebuilt.json"
)

N_BACKGROUND = 100   # mostres de fons per al GradientExplainer
N_EXPLAIN = 200      # mostres a explicar (subconjunt del test)
RANDOM_STATE = 42


def load_sequences():
    z = np.load(SEQUENCES_PATH, allow_pickle=True)
    X = z["X"].astype(np.float32)          # (N, 8, 9)
    y = z["y"].astype(np.float32)
    week_start = pd.to_datetime(z["week_start"])
    iso3 = z["iso3"]
    feature_names = list(z["feature_names"])
    return X, y, week_start, iso3, feature_names


def split_test(X, y, week_start, iso3):
    """Test = origen >= 2024-01-01 (mateixa purga que el pipeline v3)."""
    test_start = pd.Timestamp("2024-01-01")
    mask = week_start >= test_start
    return X[mask], y[mask], week_start[mask], iso3[mask]


def load_model(strategy):
    ckpt_path = (
        PROJECT / "models"
        / f"transfer_influenza_a_transformer_{strategy}_v3_purged_rebuilt_best.pt"
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_features = ckpt["n_features"]
    d_model = ckpt["state_dict"]["position"].shape[-1]
    max_len = ckpt["state_dict"]["position"].shape[1]
    layers = len({int(k.split(".")[1]) for k in ckpt["state_dict"]
                  if k.startswith("blocks.")})
    model = TransformerRegressor(
        n_features=n_features, d_model=d_model, heads=4,
        layers=layers, dropout=0.0, max_length=max_len,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def main():
    X, y, week_start, iso3, feature_names = load_sequences()
    X_test, y_test, ws_test, iso3_test = split_test(X, y, week_start, iso3)
    print(f"Test: {len(X_test)} seqüències | features: {feature_names}")

    rng = np.random.default_rng(RANDOM_STATE)
    idx_explain = rng.choice(len(X_test), size=min(N_EXPLAIN, len(X_test)),
                             replace=False)
    idx_bg = rng.choice(len(X_test), size=min(N_BACKGROUND, len(X_test)),
                        replace=False)

    X_exp = X_test[idx_explain]
    X_bg = X_test[idx_bg]

    # GradientExplainer requereix un model que retorni un tensor 1D
    # i que accepti el tensor 3D (batch, timesteps, features).
    for strategy in STRATEGIES:
        print(f"\nExplicant estrategia: {strategy}")
        model, ckpt = load_model(strategy)

        explainer = shap.GradientExplainer(model, X_bg)
        shap_values = explainer.shap_values(X_exp)
        # shap_values: llista de arrays o array (N, 8, 9)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        out_dir = OUT_DIR / strategy
        out_dir.mkdir(parents=True, exist_ok=True)

        np.save(out_dir / "shap_values.npy", shap_values)

        # Importància global per feature (mitjana sobre mostres i timesteps)
        feat_imp = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": np.abs(shap_values).mean(axis=(0, 1)),
        }).sort_values("mean_abs_shap", ascending=False)
        feat_imp.to_csv(out_dir / "feature_importance.csv", index=False)

        # Importància temporal (mitjana sobre mostres i features)
        timesteps = np.arange(shap_values.shape[1])
        temp_imp = pd.DataFrame({
            "timestep": timesteps,
            "mean_abs_shap": np.abs(shap_values).mean(axis=(0, 2)),
        })
        temp_imp.to_csv(out_dir / "temporal_importance.csv", index=False)

        # Beeswarm aplanant (N, 8*9) per visualitzar feature x timestep
        X_flat = X_exp.reshape(len(X_exp), -1)
        sv_flat = shap_values.reshape(len(shap_values), -1)
        labels = [f"{f}_t{t}" for t in timesteps for f in feature_names]

        plt.figure(figsize=(12, 7))
        shap.summary_plot(sv_flat, X_flat, feature_names=labels,
                          plot_type="dot", show=False, max_display=25)
        plt.tight_layout()
        plt.savefig(out_dir / "beeswarm_features.png", dpi=180,
                    bbox_inches="tight")
        plt.close()

        # Beeswarm per timestep (mitjana sobre features)
        sv_time = shap_values.mean(axis=2)
        plt.figure(figsize=(8, 4))
        shap.summary_plot(sv_time, X_exp.mean(axis=2),
                          feature_names=[f"t{t}" for t in timesteps],
                          plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(out_dir / "bar_timesteps.png", dpi=180,
                    bbox_inches="tight")
        plt.close()

        print(f"  Fet -> {out_dir}")


if __name__ == "__main__":
    main()