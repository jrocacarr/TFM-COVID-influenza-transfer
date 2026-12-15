# Predicció de la gravetat i impacte de brots epidèmics

Projecte de recerca del TFM. El repositori conté dues línies complementàries:

1. Construcció d'índexs descriptius d'impacte epidemiològic i vulnerabilitat contextual.
2. Predicció de mortalitat reportada futura mitjançant models clàssics i xarxes neuronals, amb avaluació temporal, geogràfica i interpretabilitat.

## Abast i definicions

- **IES**: índex d'impacte epidemiològic-sanitari, basat en transmissibilitat i mortalitat. La dimensió clínica s'analitza com a extensió quan la cobertura ho permet.
- **VSE**: component de vulnerabilitat socioeconòmica, construït amb indicadors demogràfics, econòmics i de condicions de vida.
- **IGC**: combinació de l'IES i el VSE amb ponderació principal 0,75/0,25 i anàlisi de sensibilitat.

En la implementació actual, el VSE no incorpora encara un component climàtic explícit. Les variables climàtiques es conserven al panell i s'utilitzen com a predictors contextuals als experiments predictius. Per tant, l'IGC actual no s'ha de descriure com un índex climàtic i socioeconòmic complet.

Els objectius predictius mensuals i setmanals són proxies de mortalitat reportada futura. No són escales clíniques universals de gravetat ni s'han d'interpretar com a mesures causals.

## Estructura del repositori

```text
.
├── configs/                 # Configuracions de fonts i experiments
├── data/                    # Datasets versionats i dades locals
├── docs/                    # Diccionari i decisions metodològiques
├── notebooks/               # Auditoria, construcció d'índexs i experiments
├── scripts/                 # Punts d'entrada executables
├── src/epipred/             # Codi modular del projecte
├── tests/                   # Proves unitàries
├── models/                  # Checkpoints i models entrenats (no versionats)
└── results/                 # Mètriques, prediccions i figures (no versionats)
```

Les dades originals i els fitxers intermedis de `data/raw/`, `data/interim/` i `data/processed/` s'exclouen de Git. Alguns datasets derivats i els artefactes preparats per al deep learning que es troben directament a `data/` sí que estan versionats. Consulta `data/README.md` per conèixer les fonts, els formats esperats i els passos de preparació.

## Requisits i instal·lació

Es requereix **Python 3.10 o superior**. Es recomana crear un entorn virtual des de l'arrel del repositori.

A Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

A Linux o macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Execució

Executa les ordres des de l'arrel del repositori.

### Proves

```bash
pytest -q
```

### Models clàssics setmanals

```bash
python -m scripts.train_weekly_baselines
```

### Deep learning: MLP, GRU, LSTM i Transformer

```bash
python -m scripts.train_deep_learning
```

Per afegir l'avaluació geogràfica Leave-One-Region-Out (LORO):

```bash
python -m scripts.train_deep_learning --loro
```

### Interpretabilitat: Tree SHAP i Gradient SHAP

```bash
python -m scripts.run_shap
```

### Transfer learning

```bash
python -m scripts.train_transfer_learning
```

L'execució de transfer learning requereix dades de destí harmonitzades i checkpoints compatibles amb l'arquitectura, les variables, l'ordre de les variables i les dimensions esperades.

Els scripts necessiten els panells locals descrits a `data/README.md`. L'entrenament profund desa checkpoints a `models/` i mètriques o prediccions a `results/`. Aquests artefactes locals no es versionen a Git.

## Reproducibilitat i límits d'interpretació

- Les particions temporals, les purgues, els predictors i els objectius es defineixen a `configs/`.
- Els imputadors i escaladors s'ajusten únicament amb les dades d'entrenament, per evitar filtracions d'informació entre particions.
- La transferència s'executa només quan existeixen dades harmonitzades i checkpoints compatibles en arquitectura, variables, ordre i dimensions.
- SHAP descriu contribucions al comportament del model; no demostra causalitat.

Les fonts, la cobertura, les transformacions i les decisions de preparació de dades estan documentades a `data/README.md` i a `docs/`.
