"""
SHAP per als models de few-shot learning (Hantavirus).
Adapta el mateix esquema que run_shap_igcc.py: TreeExplainer si el
model final és un arbre (RF/XGB), o GradientExplainer si és una xarxa.

Genera:
  results/shap_fewshot/<model>/shap_values.csv
  results/shap_fewshot/<model>/importance.csv
  results/shap_fewshot/<model>/beeswarm.png
  results/shap_fewshot/<model>/bar.png
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]

# --- Configuració (adapta-ho al few-shot learning.ipynb) -------------
FEWSHOT_DIR = PROJECT / "hantavirus_fewshot_results"
MODELS_DIR = PROJECT / "models" / "fewshot_hantavirus"   # si hi són
OUT_DIR = PROJECT / "results" / "shap_fewshot"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "hantavirus_cases_future_4w"   # ajusta-ho
DATASET_PATH = PROJECT / "data" / "processed" / "hantavirus_weekly_panel.csv"

MODEL_FILES = [
    # "random_forest.joblib",
    # "xgboost.joblib",
    # "mlp.pt",
]


def load_data():
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    return df


def main():
    df = load_data()
    # Selecciona les mateixes files que el few-shot (shots + query)
    # Si el notebook guarda els índexs en un JSON, llegeix-los.
    # Aquí es mostra un exemple genèric:
    X = df.drop(columns=[TARGET], errors="ignore")
    y = df[TARGET] if TARGET in df.columns else None

    if not MODEL_FILES:
        print("No hi ha models definits a MODEL_FILES. "
              "Afegeix-los segons el contingut de hantavirus_fewshot_results/.")
        return

    for fname in MODEL_FILES:
        path = MODELS_DIR / fname
        if not path.exists():
            print(f"[skip] No existeix: {path}")
            continue

        out_dir = OUT_DIR / path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        if path.suffix == ".joblib":
            model = joblib.load(path)
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
            pd.DataFrame(shap_values, columns=X.columns).to_csv(
                out_dir / "shap_values.csv", index=False
            )
            imp = pd.DataFrame({
                "feature": X.columns,
                "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            }).sort_values("mean_abs_shap", ascending=False)
            imp.to_csv(out_dir / "importance.csv", index=False)

            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X, plot_type="dot", show=False,
                              max_display=20)
            plt.tight_layout()
            plt.savefig(out_dir / "beeswarm.png", dpi=180, bbox_inches="tight")
            plt.close()

            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X, plot_type="bar", show=False,
                              max_display=20)
            plt.tight_layout()
            plt.savefig(out_dir / "bar.png", dpi=180, bbox_inches="tight")
            plt.close()

        print(f"Fet: {fname} -> {out_dir}")


if __name__ == "__main__":
    main()