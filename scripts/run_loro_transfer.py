"""
LORO per als models de transfer learning v3.

Agrupa els països per regió (continent) i, per cada fold, elimina
tota la regió dels conjunts de train i validation; avalua sobre test.

Genera:
  results/loro_transfer/<strategy>/loro_predictions.csv
  results/loro_transfer/<strategy>/loro_metrics.csv
  results/loro_transfer/<strategy>/loro_summary.json
"""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from epipred.deep_models import TransformerRegressor

OUT_DIR = PROJECT / "results" / "loro_transfer"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = ["scratch", "frozen_encoder", "full_finetuning"]
SEQUENCES_PATH = (
    PROJECT / "data" / "processed" / "transfer_inputs"
    / "influenza_a_transfer_sequences_v3_purged_rebuilt.npz"
)

SEQUENCE_LENGTH = 8
HORIZON = 4
VALIDATION_START = pd.Timestamp("2023-01-02")
TEST_START = pd.Timestamp("2024-01-01")
TRAIN_CUTOFF = VALIDATION_START - pd.Timedelta(weeks=HORIZON)
VALIDATION_CUTOFF = TEST_START - pd.Timedelta(weeks=HORIZON)

BATCH_SIZE = 256
MAX_EPOCHS = 40
PATIENCE = 8
LEARNING_RATES = {"scratch": 3e-4, "frozen_encoder": 3e-4,
                  "full_finetuning": 1e-4}
WEIGHT_DECAY = 1e-5
DROPOUT = 0.2
RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sequences():
    z = np.load(SEQUENCES_PATH, allow_pickle=True)
    X = z["X"].astype(np.float32)
    y = z["y"].astype(np.float32)
    y_log = z["y_log"].astype(np.float32)
    week_start = pd.to_datetime(z["week_start"])
    iso3 = z["iso3"]
    return X, y, y_log, week_start, iso3


def assign_region(iso3_array):
    # mateix mapatge bàsic que run_loro_igcc.py
    continents = {
        "Africa": ["DZA","AGO","BEN","BWA","BFA","BDI","CMR","CPV","CAF","TCD",
                   "COM","COD","COG","CIV","DJI","EGY","GNQ","ERI","SWZ","ETH",
                   "GAB","GMB","GHA","GIN","GNB","KEN","LSO","LBR","LBY","MDG",
                   "MWI","MLI","MRT","MUS","MAR","MOZ","NAM","NER","NGA","RWA",
                   "STP","SEN","SYC","SLE","SOM","ZAF","SSD","SDN","TZA","TGO",
                   "TUN","UGA","ZMB","ZWE"],
        "Americas": ["ARG","BHS","BRB","BLZ","BOL","BRA","CAN","CHL","COL","CRI",
                     "CUB","DMA","DOM","ECU","SLV","GRD","GTM","GUY","HTI","HND",
                     "JAM","MEX","NIC","PAN","PRY","PER","PRI","KNA","LCA","VCT",
                     "SUR","TTO","USA","URY","VEN"],
        "Asia": ["AFG","ARM","AZE","BHR","BGD","BTN","BRN","KHM","CHN","CYP",
                 "GEO","IND","IDN","IRN","IRQ","ISR","JPN","JOR","KAZ","KWT",
                 "KGJ","LAO","LBN","MYS","MDV","MNG","MMR","NPL","PRK","OMN",
                 "PAK","PHL","QAT","KOR","SAU","SGP","LKA","SYR","TJK","THA",
                 "TLS","TUR","TKM","ARE","UZB","VNM","YEM"],
        "Europe": ["ALB","AND","AUT","BLR","BEL","BIH","BGR","HRV","CZE","DNK",
                   "EST","FIN","FRA","DEU","GRC","HUN","ISL","IRL","ITA","LVA",
                   "LIE","LTU","LUX","MLT","MDA","MCO","MNE","NLD","MKD","NOR",
                   "POL","PRT","ROU","RUS","SMR","SRB","SVK","SVN","ESP","SWE",
                   "CHE","UKR","GBR"],
        "Oceania": ["AUS","FJI","KIR","MHL","FSM","NRU","NZL","PLW","PNG","WSM",
                    "SLB","TON","TUV","VUT"],
    }
    iso_to_region = {iso: reg for reg, isos in continents.items() for iso in isos}
    return np.array([iso_to_region.get(c, "Other") for c in iso3_array])


def build_model_from_ckpt(ckpt):
    n_features = ckpt["n_features"]
    d_model = ckpt["state_dict"]["position"].shape[-1]
    max_len = ckpt["state_dict"]["position"].shape[1]
    layers = len({int(k.split(".")[1]) for k in ckpt["state_dict"]
                  if k.startswith("blocks.")})
    return TransformerRegressor(
        n_features=n_features, d_model=d_model, heads=4,
        layers=layers, dropout=DROPOUT, max_length=max_len,
    )


def train_one(model, train_loader, val_loader, lr, strategy):
    criterion = nn.MSELoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )

    best_loss = float("inf")
    best_state = None
    patience = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                val_losses.append(nn.functional.mse_loss(model(xb), yb).item())
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model


def main():
    X, y, y_log, week_start, iso3 = load_sequences()
    region = assign_region(iso3)

    dates = week_start
    test_mask = dates >= TEST_START
    test_start = TEST_START

    train_cutoff = test_start - pd.Timedelta(weeks=HORIZON)
    val_start = train_cutoff - pd.Timedelta(weeks=52)  # cualquier ventana

    regions = sorted(np.unique(region[test_mask]))

    for strategy in STRATEGIES:
        print(f"\n=== Estrategia: {strategy} ===")
        ckpt_path = (
            PROJECT / "models"
            / f"transfer_influenza_a_transformer_{strategy}_v3_purged_rebuilt_best.pt"
        )
        base_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        all_preds = []
        metrics_rows = []

        for reg in regions:
            # test: només la regió
            test_mask_reg = test_mask & (region == reg)
            if test_mask_reg.sum() == 0:
                continue

            # train: tot excepte la regió, amb purga
            train_mask = (
                (region != reg)
                & (dates < train_cutoff)
            )
            # validation: tot excepte la regió, abans de test
            val_mask = (
                (region != reg)
                & (dates >= TRAIN_CUTOFF)
                & (dates < VALIDATION_CUTOFF)
            )

            X_tr, y_tr = X[train_mask], y_log[train_mask]
            X_va, y_va = X[val_mask], y_log[val_mask]
            X_te, y_te = X[test_mask_reg], y[test_mask_reg]

            # Escalat amb train
            n_features = X.shape[2]
            x_scaler = StandardScaler().fit(X_tr.reshape(-1, n_features))
            y_scaler = StandardScaler().fit(y_tr.reshape(-1, 1))

            def tf_x(a):
                return x_scaler.transform(
                    a.reshape(-1, n_features)
                ).reshape(a.shape).astype(np.float32)

            def tf_y(a):
                return y_scaler.transform(a.reshape(-1, 1)).ravel().astype(np.float32)

            X_tr_s, X_va_s, X_te_s = tf_x(X_tr), tf_x(X_va), tf_x(X_te)
            y_tr_s, y_va_s = tf_y(y_tr), tf_y(y_va)

            train_ds = TensorDataset(
                torch.from_numpy(X_tr_s), torch.from_numpy(y_tr_s)
            )
            val_ds = TensorDataset(
                torch.from_numpy(X_va_s), torch.from_numpy(y_va_s)
            )
            test_ds = TensorDataset(
                torch.from_numpy(X_te_s), torch.from_numpy(y_te)
            )

            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                                      shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
            test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

            set_seed(RANDOM_STATE)
            model = build_model_from_ckpt(base_ckpt).to(DEVICE)
            model.load_state_dict(base_ckpt["state_dict"])

            if strategy == "frozen_encoder":
                for name, p in model.named_parameters():
                    p.requires_grad = not (name.startswith("blocks.")
                                           or name == "position")
            elif strategy == "scratch":
                # Per a scratch, no transferim res: re-inicialitzem
                model = build_model_from_ckpt(base_ckpt).to(DEVICE)

            model = train_one(model, train_loader, val_loader,
                              LEARNING_RATES[strategy], strategy)

            model.eval()
            preds_s = []
            with torch.no_grad():
                for xb, _ in test_loader:
                    xb = xb.to(DEVICE)
                    preds_s.append(model(xb).cpu().numpy().ravel())
            preds_s = np.concatenate(preds_s) if preds_s else np.array([])

            preds_log = y_scaler.inverse_transform(
                preds_s.reshape(-1, 1)
            ).ravel()
            preds_raw = np.maximum(np.expm1(np.maximum(preds_log, 0.0)), 0.0)
            y_true_raw = y[test_mask_reg]

            mae = mean_absolute_error(y_true_raw, preds_raw)
            rmse = np.sqrt(mean_squared_error(y_true_raw, preds_raw))
            r2 = r2_score(y_true_raw, preds_raw)

            all_preds.append(pd.DataFrame({
                "region": reg,
                "iso3": iso3[test_mask_reg],
                "week_start": week_start[test_mask_reg],
                "y_true": y_true_raw,
                "y_pred": preds_raw,
                "strategy": strategy,
            }))

            metrics_rows.append({
                "region": reg,
                "n": int(test_mask_reg.sum()),
                "mae": float(mae),
                "rmse": float(rmse),
                "r2": float(r2),
            })
            print(f"  {reg}: MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.3f}")

        out_dir = OUT_DIR / strategy
        out_dir.mkdir(parents=True, exist_ok=True)
        if all_preds:
            pd.concat(all_preds, ignore_index=True).to_csv(
                out_dir / "loro_predictions.csv", index=False
            )
            metrics_df = pd.DataFrame(metrics_rows)
            metrics_df.to_csv(out_dir / "loro_metrics.csv", index=False)
            summary = {
                "strategy": strategy,
                "regions": metrics_rows,
                "mean_mae": float(metrics_df["mae"].mean()),
                "mean_rmse": float(metrics_df["rmse"].mean()),
                "mean_r2": float(metrics_df["r2"].mean()),
            }
            (out_dir / "loro_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"  Resum -> {out_dir}")


if __name__ == "__main__":
    main()