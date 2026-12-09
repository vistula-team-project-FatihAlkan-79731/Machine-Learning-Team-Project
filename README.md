# Machine Learning Team Project — Urban Accident Risk Prediction System

**📄 Overleaf project:** [https://www.overleaf.com/project/6b060c04e2ca21afb91b3d88/share#e13afaa6995383fe55032fde3958ebc94222bf5a139b3d31](https://www.overleaf.com/project/6b060c04e2ca21afb91b3d88/share#e13afaa6995383fe55032fde3958ebc94222bf5a139b3d31)

*Read-only link to our paper on Overleaf, in the ACM conference proceedings format. The same paper is
also available here as a [PDF](paper/Urban_Accident_Risk_Paper.pdf).*

**🗺️ Interactive risk map:** [https://vistula-team-project-fatihalkan-79731.github.io/Machine-Learning-Team-Project/app/](https://vistula-team-project-fatihalkan-79731.github.io/Machine-Learning-Team-Project/app/) (source in [`docs/app/`](docs/app/)) — a browser app that shows the predicted risk for
every cell and three-hour window of 2024 (see [Interactive risk map](#interactive-risk-map)).

A machine learning system that predicts the risk of road traffic accidents in urban areas using
**historical accident data, traffic conditions, weather, time and road characteristics**.

The system divides Greater London into a hexagonal grid (H3, resolution 8, about 0.74 km² per
cell) and time into three-hour windows. For every cell and window it estimates the probability
that at least one police-reported injury collision will occur, using only information that is
available before the window starts. The output is a calibrated, explainable risk score that can
be ranked into risk maps and priority lists.

> **Status:** Implementation, experiments, interactive risk map and paper completed (December 2026).

---

## Final submission — timeline

Following the instructor's schedule (e-mail of 8 December 2026):

| Step | Deadline | What | Where | Status |
|------|----------|------|-------|--------|
| 1 | by 31 Dec 2026 | Implementation, testing and experiments; paper sections Literature Review, Gap Analysis, Proposed Solution, Implementation, Results | [Code](https://github.com/vistula-team-project-FatihAlkan-79731/Machine-Learning-Team-Project) · [Results](results/) · [Paper PDF](paper/Urban_Accident_Risk_Paper.pdf) · [Risk map](https://vistula-team-project-fatihalkan-79731.github.io/Machine-Learning-Team-Project/app/) | ✅ Done |
| 2 | 1–11 Jan 2027 | Paper sections Abstract, Introduction, Future Work, Conclusion, Acknowledgements, References | [Overleaf](https://www.overleaf.com/project/6b060c04e2ca21afb91b3d88/share#e13afaa6995383fe55032fde3958ebc94222bf5a139b3d31) · [Paper source](paper/) | ✅ Done |
| 3 | 11–13 Jan 2027 (labs) | Show the completed project and results on GitHub and the completed paper on Overleaf | [GitHub](https://github.com/vistula-team-project-FatihAlkan-79731/Machine-Learning-Team-Project) · [Overleaf](https://www.overleaf.com/project/6b060c04e2ca21afb91b3d88/share#e13afaa6995383fe55032fde3958ebc94222bf5a139b3d31) | Ready |
| 4 | before the exam | Each member uploads individually: ZIP of the project, ZIP of the Overleaf project, PDF of the paper | [Project ZIP](https://github.com/vistula-team-project-FatihAlkan-79731/Machine-Learning-Team-Project/archive/refs/heads/main.zip) · [Overleaf ZIP](paper/Urban_Accident_Risk_Overleaf.zip) · [Paper PDF](paper/Urban_Accident_Risk_Paper.pdf) | Each member |
| 5 | 14 Jan 2027, 19:00–20:55, MS Teams | Final exam: 5-minute group presentation, all five members attend | [Presentation](https://vistula-team-project-fatihalkan-79731.github.io/Machine-Learning-Team-Project/presentation/) · [PDF](presentations/final/Final_Presentation.pdf) · [Speaker notes](presentations/final/speaker_notes.md) | Ready |

---

## Team

| Name | Student ID |
|------|-----------|
| Fatih Alkan | 79731 |
| Denzel Blessing Sibanda | 79826 |
| Solomon Mbedzi | 79788 |
| Helin Agze Gulec | 79879 |
| Furkan Çokpınar | 79791 |

---

## Approach at a glance

| Stage | What we do |
|-------|-----------|
| Data acquisition | STATS19 collisions, DfT traffic counts, Open-Meteo weather, OpenStreetMap roads, calendar |
| Alignment | Map every record to an H3 cell and a 3-hour window |
| Preprocessing | Filter to London, clean, deduplicate, aggregate, handle missing values |
| Feature engineering | Accident history (decayed, spatial lags), traffic exposure, weather, time, road features |
| Validation | Chronological split: train 2018–2022, validation 2023, test 2024 |
| Models | Historical-rate baseline, logistic regression, random forest, MLP, XGBoost, **LightGBM (proposed)** |
| Imbalance | Negative subsampling + prior correction, class-weighted loss |
| Calibration | Isotonic regression on the validation year |
| Evaluation | PR-AUC (primary), Recall@k, ROC-AUC, F1, Brier score, block-bootstrap confidence intervals |
| Explainability | TreeSHAP global and local explanations, risk maps |

## Documents

| Document | Description |
|----------|-------------|
| [Paper (PDF)](paper/Urban_Accident_Risk_Paper.pdf) | Gap Analysis and Proposed Solution, with figures, tables, equations and references |
| [Paper on Overleaf](https://www.overleaf.com/project/6b060c04e2ca21afb91b3d88/share#e13afaa6995383fe55032fde3958ebc94222bf5a139b3d31) | The same paper in the team's Overleaf project (read-only link) |
| [Presentation (PDF)](presentations/proposed-solution/Proposed_Solution_Presentation.pdf) | Proposed Solution presentation, five presenters, with speaking notes in its [README](presentations/proposed-solution/README.md) |
| [PROJECT.md](PROJECT.md) | Complete project content in one Markdown document |
| [REPORT.md](REPORT.md) | Progress report for the current stage |
| [docs/project_plan.md](docs/project_plan.md) | Phases, tasks and compute plan |
| [docs/data_sources.md](docs/data_sources.md) | Data downloads, licences and notes |

---

## Data sources

All data are open and free. Raw data are **not** committed to this repository; see
[`docs/data_sources.md`](docs/data_sources.md) for download instructions and licences.

| Factor group | Source | Licence |
|--------------|--------|---------|
| Historical accidents | DfT Road Safety Data (STATS19) | Open Government Licence v3.0 |
| Traffic conditions | DfT road traffic statistics (AADF) and table TRA0307 | Open Government Licence v3.0 |
| Weather | Open-Meteo Historical Weather API (ECMWF IFS / ERA5-Land) | CC BY 4.0 |
| Road characteristics | OpenStreetMap via OSMnx | ODbL |
| Time and calendar | `holidays` package, solar position | — |

---

## Repository structure

```
.
├── configs/              # Experiment configuration (study area, years, grid, splits)
├── data/                 # Local data folders (ignored by git, except .gitkeep)
│   ├── raw/              # Original downloads, never edited
│   ├── interim/          # Cleaned, per-source intermediate files
│   ├── processed/        # Model-ready cell-window tables (Parquet)
│   └── external/         # Boundaries and other reference data
├── docs/                 # Project plan, data sources, meeting notes
├── models/               # Trained model files (ignored by git)
├── notebooks/            # Jupyter notebooks for EDA and experiments
├── paper/                # LaTeX source and PDF of the project paper (Overleaf)
├── presentations/        # Presentation slides (PDF and LaTeX source)
├── reports/figures/      # Figures exported for the paper and presentations
├── scripts/              # Command-line entry points (download, build, train, evaluate)
├── src/uarps/            # Python package: Urban Accident Risk Prediction System
│   ├── data/             # Loading and cleaning of each data source
│   ├── features/         # Temporal, historical and spatial feature engineering
│   ├── models/           # Baselines, calibration, training
│   └── evaluation/       # Metrics, temporal splits, bootstrap confidence intervals
└── tests/                # Unit tests (pytest)
```

---

## Getting started

```bash
git clone https://github.com/FatihAlkan79731/Machine-Learning-Team-Project.git
cd Machine-Learning-Team-Project

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .

pytest                               # run the unit tests
```

**Google Colab:** clone the repository in a notebook cell, then run
`pip install -r requirements.txt` and `pip install -e .`.

Download the collision data (example):

```bash
python scripts/download_data.py stats19 --years 2018 2019 2020 2021 2022 2023 2024
```

---

## Results

Test year 2024 (7.06 million cell-windows, 0.29% contain at least one collision), evaluated
once after all choices were fixed on 2023. 2025 is an additional out-of-time year.

| Model | PR-AUC 2024 | ROC-AUC 2024 | Recall@5% | Recall@10% | PR-AUC 2025 |
|-------|------------:|-------------:|----------:|-----------:|------------:|
| B0 Historical rate | 0.0115 | 0.789 | 26.1% | 40.4% | 0.0116 |
| B1 Logistic regression | 0.0134 | 0.817 | 28.3% | 45.0% | 0.0135 |
| B2 Random forest | 0.0138 | 0.819 | 28.6% | 44.8% | 0.0139 |
| B3 MLP | 0.0139 | 0.821 | 29.0% | 45.3% | 0.0140 |
| B4 XGBoost | 0.0140 | 0.822 | 29.2% | 45.5% | 0.0142 |
| **LightGBM (proposed)** | 0.0140 | 0.822 | 29.2% | 45.6% | 0.0141 |

* Flagging the 5% of cell-windows with the highest predicted risk captures about 29% of all
  collision windows (B0: 26%); the top 10% capture about 46%.
* LightGBM and XGBoost are equally good (bootstrap interval of the PR-AUC difference includes 0);
  both are clearly better than the historical, linear and random-forest baselines.
* After prior correction and isotonic calibration the predicted probabilities are well calibrated
  (ECE ≈ 0.0001).
* Ablation, imbalance, validation, leakage and weather experiments (E2–E6), calibration (E7) and
  TreeSHAP explanations (E8) are reported in the paper; all numbers are in
  [`results/metrics/`](results/metrics/) and figures in [`results/figures/`](results/figures/).

---

## Interactive risk map

[`docs/app/`](docs/app/) is a static web application (no server needed):

* choose a date and three-hour window of 2024 and see the calibrated risk of every cell,
* compare with the collisions that actually happened and highlight the top-5% alert cells,
* click a cell for its rank, road and traffic profile and a TreeSHAP explanation.

Run it locally with `cd docs/app && python -m http.server 8000` and open http://localhost:8000.
It is published with GitHub Pages at https://vistula-team-project-fatihalkan-79731.github.io/Machine-Learning-Team-Project/app/.

---

## Reproducing the results

```bash
python scripts/acquire_data.py          # download STATS19, DfT traffic, Open-Meteo weather, OSM
python scripts/build_features.py        # build the feature store (about 12 GB)
python scripts/run_experiments.py       # HPO, models, evaluation, experiments E2-E8
python scripts/make_figures.py          # figures in results/figures
python scripts/export_paper_assets.py   # numbers and tables for the paper
python scripts/export_app_data.py       # data files for the interactive map
```

---

## How we work

* `main` always contains reviewed, working code. Nobody commits directly to `main`.
* `develop` is the integration branch. Feature branches are merged into `develop` through pull requests.
* Each work package has its own branch (`feature/...`), and the paper has its own branch (`paper/...`).

The full workflow, branch list, commit conventions and review rules are in
[`CONTRIBUTING.md`](CONTRIBUTING.md). Tasks and milestones are tracked in GitHub Issues; the
plan is summarised in [`docs/project_plan.md`](docs/project_plan.md).

---

## Paper

The paper is written in LaTeX. The source in [`paper/`](paper/) can be compiled locally with
`latexmk -pdf main.tex` or uploaded to Overleaf (see [`paper/README.md`](paper/README.md)).
