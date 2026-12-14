# Predicció de la gravetat i impacte de brots epidèmics

Projecte de recerca del TFM. El repositori conté dues línies complementàries:

1. Construcció d'índexs descriptius d'impacte epidemiològic i vulnerabilitat contextual.
2. Predicció de mortalitat reportada futura mitjançant models clàssics i xarxes neuronals, amb avaluació temporal, geogràfica i interpretabilitat.

## Abast i definicions

- **IES**: índex d'impacte epidemiològic-sanitari, basat en transmissibilitat i mortalitat. La dimensió clínica s'analitza com a extensió quan la cobertura ho permet.
- **VSE**: component de vulnerabilitat socioeconòmica, construït amb indicadors demogràfics, econòmics i de condicions de vida.
- **IGC**: combinació de l'IES i el VSE amb ponderació principal 0,75/0,25 i anàlisi de sensibilitat.

En la implementació actual, el VSE no incorpora encara un component climàtic explícit. Les variables climàtiques es conserven al panell i s'utilitzen com a predictors contextuals als experiments predictius. No s'ha de descriure l'IGC actual com un índex climàtic i socioeconòmic complet.

Els objectius predictius mensuals i setmanals són proxies de mortalitat reportada futura. No són escales clíniques universals de gravetat ni s'han d'interpretar com a mesures causals.

## Estructura

```text
.
├── configs/                 # Configuracions de fonts i experiments
├── data/                    # Dades locals (no versionades)
├── docs/                    # Diccionari i decisions metodològiques
├── notebooks/               # Auditoria, índexs i experiments
├── scripts/                 # Punts d'entrada executables
├── src/epipred/             # Codi modular
├── tests/                   # Proves unitàries
├── models/                  # Checkpoints (no versionats)
└── results/                 # Mètriques i figures (no versionades)

## Instal·lació
Es recomana Python 3.10 o 3.11 i un entorn virtual:

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

## Execució

Executa les ordres des de l'arrel del repositori:
# Proves unitàries
pytest -q

# Models clàssics setmanals
python -m scripts.train_weekly_baselines

# Deep learning: MLP, GRU, LSTM i Transformer
python -m scripts.train_deep_learning

# Afegir validació geogràfica LORO
python -m scripts.train_deep_learning --loro

# Tree SHAP i Gradient SHAP
python -m scripts.run_shap

# Transfer learning (requereix dades de destí i checkpoints compatibles)
python -m scripts.train_transfer_learning

Els scripts requereixen els panells locals descrits a data/README.md. L'entrenament profund desa checkpoints a models/ i mètriques/prediccions a results/; aquests artefactes no es pugen a Git.

## Reproducibilitat i límits
Les particions temporals, purgues, predictors i objectius es defineixen a configs/.

Els imputadors i escaladors s'ajusten només amb dades d'entrenament.

La transferència s'executa únicament quan existeixen dades harmonitzades i checkpoints compatibles en arquitectura, variables, ordre i dimensions.

SHAP descriu contribucions al comportament del model; no demostra causalitat.

Les fonts, cobertura, transformacions i decisions estan documentades a data/README.md i docs/.