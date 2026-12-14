"""
SHAP (TreeExplainer) per als models baseline IGC-C.
Llegeix els models de models/baselines_igcc/ i el dataset de
data/processed/dataset_epidemiologic_igcc_v1.csv (o el que
defineixi el notebook 03_models_baseline_igcc.ipynb).

Genera:
  results/shap_igcc/<model>_<featureset>/shap_values.csv
  results/shap_igcc/<model>_<featureset>/importance.csv
  results/shap_igcc/<model>_<featureset>/beeswarm.png
  results/shap_igcc/<model>_<featureset>/bar.png
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT / "models" / "baselines_igcc"
OUT_DIR = PROJECT / "results" / "shap_igcc"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Configuració (ajusta-ho al notebook 03) -------------------------
TARGET = "igc_c_future_4w"
TRAIN_YEARS = [2020, 2021, 2022, 2023]
TEST_YEAR = 2025
PURGE_WEEKS = 5

# Ruta del dataset (la mateixa que fa servir el notebook)
DATASET_PATH = PROJECT / "data" / "processed" / "dataset_epidemiologic_igcc_v1.csv"

# Feature sets que vols explicar (els que tinguin model a models/baselines_igcc)
FEATURE_SETS = [
    "index_history",
    "rates_history",
    "index_plus_context",
    "rates_plus_context",
]

MODELS = ["random_forest", "xgboost"]


def load_dataset():
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.dropna(subset=["week_start", TARGET]).copy()
    return df


def split_test(df):
    """Partició temporal equivalent a la del notebook 03."""
    test_start = pd.Timestamp(year=TEST_YEAR, month=1, day=1)
    test_cutoff = test_start - pd.Timedelta(weeks=PURGE_WEEKS)

    # Test: origen >= TEST_START (les etiquetes futures ja són 2025+)
    test_mask = df["week_start"] >= test_start
    return df.loc[test_mask].reset_index(drop=True)


def get_feature_columns(df, feature_set):
    """
    Reutilitza la mateixa lògica de selecció de features que el notebook.
    Si el notebook guarda la llista de columnes en un JSON, llegeix-la.
    Aquí es replica l'esquema estàndard:
      - index_history: lags i mitjanes de ies, vse, ic, igc, igc_c
      - rates_history: lags i mitjanes de cases/morts per milió
      - *_plus_context: els anteriors + columnes de context
    """
    meta_cols = {
        "iso3", "country", "week_start", "year", "week",
        TARGET, "igc_c_future_4w", "igc_future_4w",
    }
    all_cols = [c for c in df.columns if c not in meta_cols]

    # Columnes de context (World Bank, JMP, clima...)
    context_prefixes = (
        "wb_", "jmp_", "pop_", "gdp_", "climate_", "temp_", "precip_",
        "who_", "context_", "demographic_",
    )
    context_cols = [c for c in all_cols if c.startswith(context_prefixes)]

    if feature_set == "index_history":
        return [c for c in all_cols if c.startswith(("ies", "vse", "ic", "igc"))
                and c not in context_cols]
    if feature_set == "rates_history":
        return [c for c in all_cols if c.startswith(("cases", "deaths", "rate"))
                and c not in context_cols]
    if feature_set == "index_plus_context":
        return [c for c in all_cols if c.startswith(("ies", "vse", "ic", "igc"))]
    if feature_set == "rates_plus_context":
        return [c for c in all_cols if c.startswith(("cases", "deaths", "rate"))]
    raise ValueError(f"Feature set desconegut: {feature_set}")


def explain_one(model_path, df_test, feature_set, model_name):
    if not model_path.exists():
        print(f"  [skip] No existeix: {model_path}")
        return

    model = joblib.load(model_path)
    feature_cols = get_feature_columns(df_test, feature_set)

    # Algunes columnes poden ser NaN; el model ja ha après a imputar-les.
    X_test = df_test[feature_cols].copy()

    # TreeExplainer funciona directament sobre el Pipeline (imputer + model)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    out_dir = OUT_DIR / f"{model_name}_{feature_set}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Valors SHAP per mostra
    pd.DataFrame(shap_values, columns=feature_cols).to_csv(
        out_dir / "shap_values.csv", index=False
    )

    # 2. Importància global (mitjana |SHAP|)
    importance = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(out_dir / "importance.csv", index=False)

    # 3. Beeswarm i bar
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="dot", show=False,
                      max_display=20)
    plt.tight_layout()
    plt.savefig(out_dir / "beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False,
                      max_display=20)
    plt.tight_layout()
    plt.savefig(out_dir / "bar.png", dpi=180, bbox_inches="tight")
    plt.close()

    print(f"  Fet: {model_name}_{feature_set} -> {out_dir}")


def main():
    df = load_dataset()
    df_test = split_test(df)
    print(f"Mostres de test: {len(df_test)}")

    for feature_set in FEATURE_SETS:
        for model_name in MODELS:
            model_path = MODELS_DIR / f"{model_name}_{feature_set}.joblib"
            print(f"Explicant {model_path.name} ...")
            explain_one(model_path, df_test, feature_set, model_name)


if __name__ == "__main__":
    main()