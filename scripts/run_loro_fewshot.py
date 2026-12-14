"""
LORO per als models de few-shot learning (Hantavirus).
Adapta el mateix esquema que run_loro_igcc.py: per cada regió,
s'entrena amb els shots de les altres regions i s'avalua sobre
els query de la regió exclosa.

Genera:
  results/loro_fewshot/<model>/loro_predictions.csv
  results/loro_fewshot/<model>/loro_metrics.csv
  results/loro_fewshot/<model>/loro_summary.json
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "results" / "loro_fewshot"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "hantavirus_cases_future_4w"
DATASET_PATH = PROJECT / "data" / "processed" / "hantavirus_weekly_panel.csv"
MODELS_DIR = PROJECT / "models" / "fewshot_hantavirus"

# Si el few-shot guarda els índexs de shots/query en JSON,
# carrega'ls aquí:
SHOTS_INDEX_PATH = PROJECT / "hantavirus_fewshot_results" / "shots_index.json"
QUERY_INDEX_PATH = PROJECT / "hantavirus_fewshot_results" / "query_index.json"


def load_dataset():
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    return df


def assign_region(df):
    # mateix mapatge bàsic (o usa la teva columna real)
    from importlib import import_module
    # Aquí pots importar la funció de run_loro_igcc si la vols reutilitzar
    continents = {
        "Europe": ["ESP","FRA","DEU","ITA","PRT","GBR","IRL","NLD","BEL",
                   "LUX","CHE","AUT","POL","CZE","SVK","HUN","SVN","HRV",
                   "BGR","ROU","GRC","SWE","NOR","DNK","FIN","EST","LVA",
                   "LTU","MLT","CYP"],
        "Americas": ["USA","CAN","MEX","BRA","ARG","CHL","COL","PER","VEN",
                     "ECU","BOL","PRY","URY","PAN","CRI","GTM","HND","SLV",
                     "NIC","CUB","DOM","HTI","JAM","TTO"],
        "Asia": ["CHN","JPN","KOR","IND","IDN","PHL","THA","VNM","MYS","SGP",
                 "PAK","BGD","LKA","NPL","IRN","IRQ","SAU","ARE","ISR","TUR",
                 "KAZ","UZB","RUS"],
        "Africa": ["ZAF","NGA","KEN","ETH","EGY","MAR","DZA","TUN","GHA",
                   "CIV","SEN","CMR","TZA","UGA","ZMB","ZWE","MOZ","AGO",
                   "BWA","NAM"],
        "Oceania": ["AUS","NZL","FJI","PNG"],
    }
    iso_to_region = {iso: reg for reg, isos in continents.items() for iso in isos}
    df["region"] = df["iso3"].map(iso_to_region).fillna("Other")
    return df


def main():
    df = load_dataset()
    df = assign_region(df)

    # Selecció de features (ajusta-ho)
    meta = {"iso3","country","week_start","year","week","region", TARGET}
    feature_cols = [c for c in df.columns if c not in meta]

    if not MODELS_DIR.exists():
        print(f"No existeix {MODELS_DIR}. Defineix els models few-shot.")
        return

    model_files = sorted(MODELS_DIR.glob("*.joblib"))
    if not model_files:
        print("No s'han trobat models .joblib a fewshot_hantavirus/.")
        return

    for mpath in model_files:
        print(f"\nModel: {mpath.name}")
        base_model = joblib.load(mpath)

        # Si tens shots/query definits, usa'ls; si no, agafa tot el test
        # i per cada regió entrena amb la resta i avalua sobre la regió.
        regions = sorted(df["region"].unique())
        all_preds = []
        metrics_rows = []

        for reg in regions:
            df_test = df[df["region"] == reg]
            df_train = df[df["region"] != reg]

            if len(df_test) == 0 or len(df_train) == 0:
                continue

            X_tr = df_train[feature_cols]
            y_tr = df_train[TARGET]
            X_te = df_test[feature_cols]
            y_te = df_test[TARGET]

            model = clone(base_model)
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)

            mae = mean_absolute_error(y_te, pred)
            rmse = np.sqrt(mean_squared_error(y_te, pred))
            r2 = r2_score(y_te, pred)

            all_preds.append(pd.DataFrame({
                "region": reg,
                "iso3": df_test["iso3"].values,
                "week_start": df_test["week_start"].values,
                "y_true": y_te.values,
                "y_pred": pred,
                "model": mpath.stem,
            }))
            metrics_rows.append({
                "region": reg,
                "n": int(len(df_test)),
                "mae": float(mae),
                "rmse": float(rmse),
                "r2": float(r2),
            })
            print(f"  {reg}: MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.3f}")

        out_dir = OUT_DIR / mpath.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        if all_preds:
            pd.concat(all_preds, ignore_index=True).to_csv(
                out_dir / "loro_predictions.csv", index=False
            )
            metrics_df = pd.DataFrame(metrics_rows)
            metrics_df.to_csv(out_dir / "loro_metrics.csv", index=False)
            summary = {
                "model": mpath.stem,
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