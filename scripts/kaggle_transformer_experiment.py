#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
IGCC - Transformer experiment (validation-only model selection).
IMPORTANT: this script deliberately NEVER loads or evaluates X_test/y_test.
Input files: sequences_igcc.npz, metadata.json, sequence_metadata.csv, deep_models.py
"""

from __future__ import annotations

import json
import random
import re
import time
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from deep_models import build_deep_model


# ---------------------------------------------------------------------
# 0. CONFIGURACIÓ
# ---------------------------------------------------------------------
DATA_DIR = Path("/kaggle/input/datasets/rojocar/igcc-deep-learning-data")
OUTPUT_DIR = Path("/kaggle/working/igcc_transformer_experiment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "igc_c_future_4w"
EXPECTED_SEQUENCE_LENGTH = 8
EXPECTED_HORIZON = 4

MAX_EPOCHS = 80
EARLY_STOPPING_PATIENCE = 12
SCHEDULER_PATIENCE = 4
MIN_DELTA = 1e-6
GRADIENT_CLIP = 1.0
NUM_WORKERS = 0

# Una sola llavor per al cribratge inicial. Les millors configuracions
# s'hauran de repetir després amb diverses llavors.
SCREENING_SEED = 42

# CANVIEU A True NOMÉS després d'haver revisat semànticament
# feature_audit.csv i confirmat que cada predictor és conegut a t.
LEAKAGE_AUDIT_CONFIRMED = False

# Els noms s'assignen a grups amb patrons. Reviseu la llista impresa
# abans d'acceptar els resultats: el nom d'una variable no prova per si
# sol que estigui disponible en el moment t.
GROUP_PATTERNS = {
    "epidemiology": [
        r"^who_", r"^covid_", r"^cases_", r"^deaths_",
        r"_cases_", r"_deaths_", r"per_million", r"hospital",
        r"\bicu\b", r"admission"
    ],
    "indices": [
        r"^igc_", r"^ies_", r"^vse_", r"^ic_", r"^igc$",
        r"^igc_c$", r"^igc_original$", r"^igc_partial$"
    ],
    "climate": [
        r"^cld", r"^dtr", r"^frs", r"^pet", r"^pre",
        r"^tmn", r"^tmp", r"^tmx", r"^vap", r"^wet",
        r"climate"
    ],
    "socioeconomic": [
        r"gdp", r"health_expenditure", r"beds", r"life_expectancy",
        r"nurses", r"physicians", r"age65", r"density",
        r"population", r"unemployment", r"urban",
        r"water", r"sanitation"
    ],
    "temporal": [
        r"^iso_year$", r"^iso_week$", r"^week_", r"^calendar_",
        r"^month$", r"^year$", r"_sin$", r"_cos$"
    ],
    "missingness": [
        r"missing", r"is_missing", r"valid_observations",
        r"coverage", r"available"
    ],
    "lags": [
        r"_lag[0-9]+$", r"_mean[0-9]+$", r"previous.*mean",
        r"rolling"
    ],
}

# Bloqueig addicional de predictors sospitosos. No és una auditoria
# semàntica completa: s'ha de revisar també feature_audit.csv i la
# construcció de cada predictor al dataset.
FORBIDDEN_FEATURE_TOKENS = (
    "future", "ahead", "next_", "lead", "forecast",
    "target", "label", "outcome", "expected"
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def matches_any(name: str, patterns: list[str]) -> bool:
    n = name.lower()
    return any(re.search(p, n) for p in patterns)


def build_feature_sets(feature_names: list[str]) -> dict[str, list[int]]:
    groups = {
        group: [i for i, name in enumerate(feature_names)
                if matches_any(name, patterns)]
        for group, patterns in GROUP_PATTERNS.items()
    }

    # Variables epidemiològiques + índexs + calendari + lags +
    # indicadors de disponibilitat relacionats.
    epi_idx = sorted(set(
        groups["epidemiology"] + groups["indices"] +
        groups["temporal"] + groups["lags"] + groups["missingness"]
    ))

    # Conjunt compacte: índexs, clima, socioeconomia i calendari.
    compact_idx = sorted(set(
        groups["indices"] + groups["climate"] +
        groups["socioeconomic"] + groups["temporal"] +
        groups["missingness"]
    ))

    result = {
        "all_after_manual_audit": list(range(len(feature_names))),
        "epi_indices_temporal": epi_idx,
        "indices_climate_socio_temporal": compact_idx,
    }

    for name, idx in result.items():
        if len(idx) == 0:
            raise ValueError(
                f"El conjunt {name} ha quedat buit. "
                "Reviseu GROUP_PATTERNS i els noms de metadata.json."
            )

    return result


def audit_features(feature_names: list[str]) -> None:
    suspicious = [
        f for f in feature_names
        if any(token in f.lower() for token in FORBIDDEN_FEATURE_TOKENS)
    ]
    if suspicious:
        raise ValueError(
            "S'han detectat predictors amb noms potencialment futurs/target. "
            "No s'inicia l'experiment fins a revisar-los:\n"
            + "\n".join(suspicious)
        )


def make_loader(X, y, batch_size, shuffle, device):
    ds = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )


def evaluate_validation(model, loader, device, y_scaler):
    model.eval()
    losses, pred_s, true_s = [], [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            p = model(xb)
            losses.append(float(nn.functional.mse_loss(p, yb).item()))
            pred_s.append(p.detach().cpu().numpy())
            true_s.append(yb.detach().cpu().numpy())

    pred_s = np.concatenate(pred_s)
    true_s = np.concatenate(true_s)
    pred = y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()
    true = y_scaler.inverse_transform(true_s.reshape(-1, 1)).ravel()

    return float(np.mean(losses)), metrics(true, pred)


def train_one(
    X_train, y_train, X_valid, y_valid, feature_names,
    feature_set_name, selected_indices, cfg, seed, device, trial_id
):
    seed_everything(seed)

    Xtr = X_train[:, :, selected_indices]
    Xv = X_valid[:, :, selected_indices]

    y_scaler = StandardScaler()
    ytr = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel().astype(np.float32)
    yv = y_scaler.transform(y_valid.reshape(-1, 1)).ravel().astype(np.float32)

    train_loader = make_loader(Xtr, ytr, cfg["batch_size"], True, device)
    valid_loader = make_loader(Xv, yv, cfg["batch_size"], False, device)

    model_cfg = {
        "d_model": cfg["d_model"],
        "heads": cfg["heads"],
        "layers": cfg["layers"],
        "dropout": cfg["dropout"],
        "max_length": EXPECTED_SEQUENCE_LENGTH,
    }
    model = build_deep_model(
        "transformer", Xtr.shape[-1], model_cfg, Xtr.shape[1]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=SCHEDULER_PATIENCE,
        min_lr=1e-6,
    )
    loss_fn = nn.MSELoss() if cfg["loss"] == "mse" else nn.HuberLoss()

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_losses = []

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Loss no finita al trial {trial_id}, època {epoch}"
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        # La selecció del checkpoint es fa exclusivament amb validation.
        val_loss, val_metrics = evaluate_validation(
            model, valid_loader, device, y_scaler
        )
        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])

        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss_mse": val_loss,
            "validation_mae": val_metrics["mae"],
            "validation_rmse": val_metrics["rmse"],
            "validation_r2": val_metrics["r2"],
            "learning_rate": current_lr,
        })

        if val_loss < best_val - MIN_DELTA:
            best_val = val_loss
            best_epoch = epoch
            stale = 0
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            stale += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Trial {trial_id} | {feature_set_name} | "
                f"epoch {epoch:02d} | train={np.mean(train_losses):.5f} "
                f"| val_MSE={val_loss:.5f} | val_MAE={val_metrics['mae']:.5f} "
                f"| best={best_epoch} | lr={current_lr:.2e}"
            )

        if stale >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None:
        raise RuntimeError(f"No s'ha desat cap checkpoint al trial {trial_id}.")

    model.load_state_dict(best_state)
    model.eval()
    best_val_metrics = None
    # Reavaluació del checkpoint seleccionat a validation, no a test.
    _, best_val_metrics = evaluate_validation(
        model, valid_loader, device, y_scaler
    )

    trial_dir = OUTPUT_DIR / f"trial_{trial_id:02d}"
    trial_dir.mkdir(exist_ok=True)

    pd.DataFrame(history).to_csv(trial_dir / "history.csv", index=False)
    torch.save({
        "state_dict": best_state,
        "architecture": "transformer",
        "feature_set": feature_set_name,
        "selected_feature_names": [feature_names[i] for i in selected_indices],
        "config": cfg,
        "seed": seed,
        "best_epoch": best_epoch,
        "target": TARGET,
        "horizon_weeks": EXPECTED_HORIZON,
        "sequence_length": EXPECTED_SEQUENCE_LENGTH,
        "target_scaler_mean": float(y_scaler.mean_[0]),
        "target_scaler_scale": float(y_scaler.scale_[0]),
    }, trial_dir / "best_transformer.pt")

    return {
        "trial_id": trial_id,
        "feature_set": feature_set_name,
        "n_features": len(selected_indices),
        **cfg,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_mse_scaled": best_val,
        "validation_mae": best_val_metrics["mae"],
        "validation_rmse": best_val_metrics["rmse"],
        "validation_r2": best_val_metrics["r2"],
        "training_seconds": time.time() - start,
        "checkpoint": str(trial_dir / "best_transformer.pt"),
    }


def main():
    print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not LEAKAGE_AUDIT_CONFIRMED:
        raise RuntimeError(
            "Aturada preventiva: reviseu feature_audit.csv i la disponibilitat "
            "temporal de cada predictor. Quan confirmeu que no hi ha leakage, "
            "canvieu LEAKAGE_AUDIT_CONFIRMED = True."
        )

    required = [
        DATA_DIR / "sequences_igcc.npz",
        DATA_DIR / "metadata.json",
        DATA_DIR / "sequence_metadata.csv",
        DATA_DIR / "feature_audit.csv",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Falten fitxers d'entrada:\n" + "\n".join(missing))

    info = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    if info.get("target") != TARGET:
        raise ValueError(f"Target inesperat a metadata.json: {info.get('target')}")
    if int(info.get("sequence_length", -1)) != EXPECTED_SEQUENCE_LENGTH:
        raise ValueError("La longitud de seqüència no coincideix amb l'experiment.")

    feature_names = list(info["features"])
    audit_features(feature_names)

    audit_df = pd.read_csv(DATA_DIR / "feature_audit.csv")
    if not {"feature", "selected"}.issubset(audit_df.columns):
        raise ValueError("feature_audit.csv no té les columnes esperades.")
    selected_audit = set(
        audit_df.loc[audit_df["selected"].astype(bool), "feature"].astype(str)
    )
    # calendar_week_sin/cos són generades pel preparador després de
    # l'exportació de feature_audit.csv; per això no hi apareixen.
    synthetic_features = {"calendar_week_sin", "calendar_week_cos"}
    missing_audit = [
        f for f in feature_names
        if f not in selected_audit and f not in synthetic_features
    ]
    if missing_audit:
        raise ValueError(
            "Metadata conté variables no marcades com selected a feature_audit.csv:\n"
            + "\n".join(missing_audit[:30])
        )

    # IMPORTANT: només carreguem les particions train i validation.
    # No llegim X_test ni y_test, encara que siguin dins del fitxer NPZ.
    with np.load(DATA_DIR / "sequences_igcc.npz", allow_pickle=False) as z:
        X_train = z["X_train"].astype(np.float32)
        y_train = z["y_train"].astype(np.float32)
        X_valid = z["X_valid"].astype(np.float32)
        y_valid = z["y_valid"].astype(np.float32)

    if X_train.ndim != 3 or X_valid.ndim != 3:
        raise ValueError("X_train/X_valid han de tenir forma [mostres, temps, variables].")
    if X_train.shape[1] != EXPECTED_SEQUENCE_LENGTH:
        raise ValueError("Longitud temporal inesperada.")
    if X_train.shape[2] != len(feature_names):
        raise ValueError("Nombre de predictors incompatible amb metadata.")
    if X_valid.shape[2] != len(feature_names):
        raise ValueError("Nombre de predictors de validation incompatible.")
    if len(X_train) != len(y_train) or len(X_valid) != len(y_valid):
        raise ValueError("X i y no tenen la mateixa longitud.")

    print("Train:", X_train.shape, "| Validation:", X_valid.shape)
    print("Features:", len(feature_names))
    print("Target:", TARGET, "| Horizon:", EXPECTED_HORIZON)
    print("2025: RESERVAT — el codi no carrega ni consulta X_test/y_test.")

    feature_sets = build_feature_sets(feature_names)
    print("\n--- COMPOSICIÓ DELS CONJUNTS DE VARIABLES ---")
    for set_name, idx in feature_sets.items():
        names = [feature_names[i] for i in idx]
        print(f"\n{set_name}: {len(names)} variables")
        print(names)

    # Cribratge petit i interpretable: 3 conjunts de variables x 4 configs.
    # Totes les configuracions conserven 4 caps; d_model és divisible per 4.
    configs = [
        {"d_model": 32, "heads": 4, "layers": 1, "dropout": 0.40,
         "learning_rate": 1e-4, "weight_decay": 1e-3,
         "batch_size": 128, "loss": "mse"},
        {"d_model": 64, "heads": 4, "layers": 1, "dropout": 0.50,
         "learning_rate": 3e-4, "weight_decay": 1e-3,
         "batch_size": 128, "loss": "mse"},
        {"d_model": 64, "heads": 4, "layers": 2, "dropout": 0.40,
         "learning_rate": 1e-4, "weight_decay": 1e-2,
         "batch_size": 256, "loss": "mse"},
        {"d_model": 64, "heads": 4, "layers": 1, "dropout": 0.40,
         "learning_rate": 3e-4, "weight_decay": 1e-3,
         "batch_size": 128, "loss": "huber"},
    ]

    results = []
    trial_id = 0
    for set_name, indices in feature_sets.items():
        for cfg in configs:
            trial_id += 1
            print("\n" + "=" * 90)
            print(f"TRIAL {trial_id}/12 | FEATURES={set_name} | CONFIG={cfg}")
            print("=" * 90)
            result = train_one(
                X_train, y_train, X_valid, y_valid, feature_names,
                set_name, indices, cfg, SCREENING_SEED, device, trial_id
            )
            results.append(result)
            pd.DataFrame(results).sort_values(
                ["validation_mae", "validation_rmse"]
            ).to_csv(OUTPUT_DIR / "screening_results_partial.csv", index=False)

    results_df = pd.DataFrame(results).sort_values(
        ["validation_mae", "validation_rmse"]
    ).reset_index(drop=True)
    results_df.to_csv(OUTPUT_DIR / "screening_results.csv", index=False)

    summary = {
        "target": TARGET,
        "sequence_length": EXPECTED_SEQUENCE_LENGTH,
        "horizon_weeks": EXPECTED_HORIZON,
        "train_samples": int(len(X_train)),
        "validation_samples": int(len(X_valid)),
        "test_accessed": False,
        "test_year": 2025,
        "selection_metric": "validation_mae (raw target scale)",
        "screening_seed": SCREENING_SEED,
        "trials": len(results_df),
        "best_trial": results_df.iloc[0].to_dict(),
        "feature_sets": {
            name: [feature_names[i] for i in idx]
            for name, idx in feature_sets.items()
        },
    }
    (OUTPUT_DIR / "experiment_metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print("CRIBRATGE COMPLETAT — NOMÉS VALIDATION 2024")
    print("=" * 90)
    print(results_df[[
        "trial_id", "feature_set", "n_features", "d_model", "layers",
        "dropout", "learning_rate", "weight_decay", "loss",
        "best_epoch", "validation_mae", "validation_rmse", "validation_r2"
    ]].to_string(index=False))
    print("\nMillor configuració per validation MAE:")
    print(results_df.iloc[0].to_string())
    print("\nResultats desats a:", OUTPUT_DIR)
    print("No s'ha carregat ni avaluat el test de 2025.")


if __name__ == "__main__":
    main()
