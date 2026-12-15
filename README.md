# Predicció de la gravetat i impacte de brots epidèmics

Projecte de recerca del TFM sobre l'impacte epidemiològic de la COVID-19 i la predicció de mortalitat reportada. El repositori agrupa dues línies de treball:

1. Construcció i anàlisi d'índexs descriptius d'impacte epidemiològic i vulnerabilitat contextual.
2. Predicció de mortalitat reportada futura amb models estadístics, models d'aprenentatge automàtic i xarxes neuronals, incloent-hi avaluació temporal, geogràfica i interpretabilitat.

## Abast i definicions

- **IES**: índex d'impacte epidemiològic-sanitari.
- **VSE**: component de vulnerabilitat socioeconòmica.
- **IGC**: índex global que integra les dimensions d'impacte epidemiològic i vulnerabilitat contextual.

En la implementació actual, el VSE no incorpora encara un component climàtic explícit. Les variables climàtiques es conserven al panell i s'utilitzen com a predictors contextuals en els experiments predictius. Per tant, l'IGC actual no s'ha de descriure com un índex climàtic i socioeconòmic complet.

Els objectius predictius mensuals i setmanals són proxies de mortalitat reportada futura. No són escales clíniques universals de gravetat ni s'han d'interpretar com a mesures causals.

## Estructura i contingut del repositori

A continuació es descriuen els directoris i els fitxers principals que formen part del repositori. Les carpetes de dades d'origen, resultats i checkpoints poden contenir fitxers locals que no es versionen a Git.

### `configs/` — Configuració

Conté els fitxers YAML que defineixen fonts, objectius i experiments:

- `sources.yaml`: fonts de dades i paràmetres de descàrrega.
- `model.yaml`: paràmetres generals dels experiments i de l'aprenentatge profund.
- `monthly_model.yaml` i `weekly_model.yaml`: conjunts de predictors, particions temporals, preprocessament, models i mètriques dels experiments mensuals i setmanals.
- `monthly_target.yaml` i `weekly_target.yaml`: definició dels objectius predictius mensual i setmanal.
- `target.yaml`: configuració addicional de l'objectiu a quatre setmanes.
- `transfer.yaml`: dominis, arquitectures, checkpoints i estratègies previstes per a transfer learning.
- `figures.yaml`: opcions per a l'exportació de figures.

### `data/` — Datasets i documentació de dades

Inclou alguns datasets derivats versionats i els fitxers de metadades necessaris per documentar les dades preparades:

- `dataset_epidemiologic_v2.csv`: panell epidemiològic general utilitzat com a base per a la construcció del conjunt posterior.
- `dataset_epidemiologic_igcc_v1.csv`: versió del panell amb les variables i els índexs utilitzats en la línia d'anàlisi corresponent.
- `deep_learning_igcc_kaggle/`: dades preparades per als experiments seqüencials de deep learning:
  - `sequences_igcc.npz`: seqüències i objectius empaquetats.
  - `metadata.json`: metadades de construcció, variables, particions i dimensions.
  - `sequence_metadata.csv`: informació associada a les seqüències.
  - `feature_audit.csv`: auditoria de les variables d'entrada.

El procés de treball preveu `data/raw/`, `data/interim/` i `data/processed/` per a dades originals, intermèdies i datasets processats, respectivament. Aquestes dades locals s'exclouen de Git. A la versió actual del repositori, `raw/` no hi consta i `interim/` i `processed/` només contenen el fitxer de control `.gitkeep`.

El detall de les fonts, les rutes esperades, els formats i les condicions d'ús es troba a [`data/README.md`](data/README.md). Els CSV i l'arxiu NPZ versionats utilitzen Git LFS.

### `docs/` — Documentació metodològica

- `data_dictionary.md`: diccionari de variables, identificadors, freqüències, objectius i arquitectures.
- `methodology_decisions.md`: decisions metodològiques, criteris d'avaluació i limitacions del projecte.

### `notebooks/` — Notebooks de treball

Conté els notebooks numerats que organitzen les diferents fases de l'estudi:

- `00_Construccio_Dataset.ipynb`: construcció i preparació del conjunt de dades.
- `01_Exploratory_Data_Analysis.ipynb`: anàlisi exploratòria.
- `02_Baseline_models.ipynb`: models de referència.
- `03_Forecasting_casos_i_defuncions.ipynb`: experiments de predicció de casos i defuncions.
- `04_deep_learning.ipynb`: experiments amb xarxes neuronals.
- `05_Transfer_learning.ipynb`: experiments de transfer learning.
- `06_few-shot_learning.ipynb`: experiments de few-shot learning.

El subdirectori `Notebooks ja executats/` conserva materials de treball i execucions anteriors, incloent-hi `build_dataset_unic.py`, `IC construction.ipynb` i notebooks experimentals complementaris. Aquests fitxers documenten processos i proves desenvolupats durant el projecte; els punts d'entrada modulars actuals també es troben a `scripts/` i `src/`.

### `scripts/` — Scripts executables i utilitats

Agrupa els punts d'entrada per preparar dades, entrenar models, avaluar-los i generar resultats. Entre els principals:

- Preparació i inspecció de dades: `build_dataset.py`, `build_master_dataset.py`, `download_who.py`, `download_worldbank.py`, `process_cru_cy.py`, `inspect_sources.py` i `audit_country_codes.py`.
- Models i entrenament: `train_baselines.py`, `train_monthly_baselines.py`, `train_weekly_baselines.py`, `train_deep_learning.py` i `train_transfer_learning.py`.
- Avaluació i interpretabilitat: scripts `run_loro_*.py`, `run_weekly_loro.py`, `run_shap*.py` i `run_weekly_shap.py`.
- Preparació i experiments específics de deep learning: `prepare_deep_learning_igcc.py`, `deep_models.py`, `kaggle_train_igcc.py` i `kaggle_transformer_experiment.py`.
- Exportació de figures: `export_tikz_figures.py`.

La carpeta també conté alguns notebooks d'experimentació complementària. Consulta els scripts i els fitxers de configuració per conèixer els arguments i les entrades requerides per a cada execució.

### `src/epipred/` — Codi Python modular

Conté la implementació reutilitzable del projecte, separada per responsabilitats: configuració, descàrrega de dades, preparació i generació de variables, models clàssics, entrenament mensual i setmanal, arquitectures i entrenament profund, avaluació, interpretabilitat i transfer learning.

### `tests/` — Proves

Conté proves unitàries per a les arquitectures de deep learning, l'avaluació, la generació de variables, el preprocessament i els processos d'entrenament mensual i setmanal.

### `models/` i `results/` — Artefactes generats

- `models/` està reservada als checkpoints i models entrenats. Al repositori només s'hi manté `.gitkeep`.
- `results/` és la destinació prevista dels resultats experimentals, com ara mètriques, prediccions i figures. No hi ha contingut de resultats versionat actualment; els artefactes generats localment s'exclouen de Git.

### Fitxers de l'arrel

- `pyproject.toml`: metadades del paquet, dependències, instal·lació i configuració de pytest.
- `requirements.txt`: llista alternativa de dependències.
- `.gitignore`: exclusions de dades locals, entorns, checkpoints, resultats i fitxers temporals.
- `.gitattributes`: configuració de Git LFS.
- `.github/workflows/tests.yml`: flux d'integració contínua per executar les proves.
- `LICENSE`: llicència del repositori.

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

Executa les ordres des de l'arrel del repositori. Els scripts necessiten els datasets locals descrits a `data/README.md` i les rutes indicades als fitxers de `configs/`.

### Proves

```bash
pytest -q
```

### Models clàssics

```bash
python -m scripts.train_monthly_baselines
python -m scripts.train_weekly_baselines
```

### Deep learning: MLP, GRU, LSTM i Transformer

```bash
python -m scripts.train_deep_learning
```

Per afegir l'avaluació geogràfica Leave-One-Region-Out (LORO), quan estigui suportada per la configuració i les dades de l'experiment:

```bash
python -m scripts.train_deep_learning --loro
```

### Interpretabilitat

```bash
python -m scripts.run_shap
```

### Transfer learning

```bash
python -m scripts.train_transfer_learning
```

La transferència requereix dades de destí harmonitzades i checkpoints compatibles en arquitectura, variables, ordre de predictors i dimensions. La configuració actual contempla grip A i grip espanyola, però això no implica que les dades ni els resultats d'aquests experiments estiguin inclosos al repositori.

## Reproducibilitat i límits d'interpretació

- Les particions temporals, les purgues, els predictors i els objectius es defineixen a `configs/`.
- Els imputadors i escaladors s'ajusten únicament amb les dades d'entrenament per evitar filtracions d'informació entre particions.
- Les dades absents no s'han d'interpretar automàticament com a zeros.
- La transferència només es pot considerar executada quan hi ha dades harmonitzades, checkpoints compatibles i mètriques calculades.
- SHAP descriu contribucions al comportament del model; no demostra causalitat.

Les fonts, la cobertura, les transformacions i les decisions de preparació de dades estan documentades a `data/README.md` i a `docs/`.
