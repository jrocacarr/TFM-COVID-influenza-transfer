"""
LORO (Leave-One-Region-Out) per als models baseline IGC-C.

Defineix les regions segons l'agrupació de països (pot ser
per continent, per regió OMS, o per grups de renda). Aquí
es fa servir una columna `region` del dataset; si no existeix,
es construeix a partir de `iso3` amb un mapatge bàsic.

Genera:
  results/loro_igcc/loro_predictions.csv
  results/loro_igcc/loro_metrics.csv
  results/loro_igcc/loro_summary.json
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "results" / "loro_igcc"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "igc_c_future_4w"
TRAIN_YEARS = [2020, 2021, 2022, 2023]
TEST_YEAR = 2025
PURGE_WEEKS = 5

DATASET_PATH = PROJECT / "data" / "processed" / "dataset_epidemiologic_igcc_v1.csv"
MODELS_DIR = PROJECT / "models" / "baselines_igcc"
FEATURE_SET = "index_history"
MODEL_NAME = "random_forest"


def load_dataset():
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.dropna(subset=["week_start", TARGET]).copy()
    return df


def assign_region(df):
    """Assigna una regió simple a partir de l'ISO3.
    Substitueix-ho per la teva agrupació real si en tens una."""
    # Mapatge bàsic per continents (exemple)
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
                 "KGZ","LAO","LBN","MYS","MDV","MNG","MMR","NPL","PRK","OMN",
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
    df["region"] = df["iso3"].map(iso_to_region).fillna("Other")
    return df


def get_feature_cols(df):
    meta = {"iso3","country","week_start","year","week","region",
            TARGET,"igc_c_future_4w","igc_future_4w"}
    return [c for c in df.columns if c not in meta
            and c.startswith(("ies","vse","ic","igc","cases","deaths","rate"))
            and not c.startswith(("wb_","jmp_","pop_","gdp_"))]


def main():
    df = load_dataset()
    df = assign_region(df)
    feature_cols = get_feature_cols(df)

    # Model base (només per obtenir la configuració; es reentrena per fold)
    base_model = joblib.load(MODELS_DIR / f"{MODEL_NAME}_{FEATURE_SET}.joblib")

    test_start = pd.Timestamp(year=TEST_YEAR, month=1, day=1)
    df_test = df[df["week_start"] >= test_start].copy()

    regions = sorted(df_test["region"].unique())
    print(f"Regions: {regions}")
    print(f"Test: {len(df_test)} files")

    all_preds = []
    metrics_rows = []

    for region in regions:
        mask_val = df_test["region"] == region
        if mask_val.sum() == 0:
            continue

        # Entrenament: tot el que NO és la regió (anys de train)
        train_mask = (
            (~mask_val)
            & (df["week_start"].dt.year.isin(TRAIN_YEARS))
        )
        df_train = df[train_mask]

        # Purga: eliminar files els objectius futurs de les quals
        # arriben al test
        train_cutoff = test_start - pd.Timedelta(weeks=PURGE_WEEKS)
        df_train = df_train[df_train["week_start"] < train_cutoff]

        X_tr = df_train[feature_cols]
        y_tr = df_train[TARGET]
        X_va = df_test.loc[mask_val, feature_cols]
        y_va = df_test.loc[mask_val, TARGET]

        model = clone(base_model)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_va)

        all_preds.append(pd.DataFrame({
            "region": region,
            "iso3": df_test.loc[mask_val, "iso3"].values,
            "week_start": df_test.loc[mask_val, "week_start"].values,
            "y_true": y_va.values,
            "y_pred": pred,
        }))

        mae = mean_absolute_error(y_va, pred)
        rmse = np.sqrt(mean_squared_error(y_va, pred))
        r2 = r2_score(y_va, pred)

        metrics_rows.append({
            "region": region,
            "n": int(mask_val.sum()),
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
        })
        print(f"  {region}: MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.3f}")

    if not all_preds:
        print("No s'ha pogut executar cap fold LORO.")
        return

    preds_df = pd.concat(all_preds, ignore_index=True)
    preds_df.to_csv(OUT_DIR / "loro_predictions.csv", index=False)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUT_DIR / "loro_metrics.csv", index=False)

    summary = {
        "model": f"{MODEL_NAME}_{FEATURE_SET}",
        "target": TARGET,
        "regions": metrics_rows,
        "mean_mae": float(metrics_df["mae"].mean()),
        "mean_rmse": float(metrics_df["rmse"].mean()),
        "mean_r2": float(metrics_df["r2"].mean()),
    }
    (OUT_DIR / "loro_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nFet. Resum -> {OUT_DIR}")


if __name__ == "__main__":
    main()