# Interactive risk map

A static web application that shows the calibrated accident risk predicted by the LightGBM model
for every H3 cell in Greater London and every three-hour window of the test year 2024.

* Choose a date and a time window to see the predicted risk of each cell.
* Observed collisions of that window are shown as circles.
* "Highlight alert cells" marks the 5% of cell-windows with the highest predicted risk in 2024.
* Click a cell to see its risk, its rank, its road and traffic characteristics and, for the
  highest-risk cell-windows, a TreeSHAP explanation by feature group.
* The "Model & method" tab summarises the data, the model and the test-year performance.

## Run locally

```bash
cd docs/app
python -m http.server 8000
# open http://localhost:8000
```

The page must be served over HTTP (not opened as a file) because it loads its data with `fetch`.

## Online

When GitHub Pages is enabled for this repository (Settings → Pages → *Deploy from a branch*,
branch `main`, folder `/docs`), the map is available at
`https://<owner>.github.io/Machine-Learning-Team-Project/app/`.

## Data files (`data/`)

| File | Content |
|------|---------|
| `meta.json` | Quantisation parameters, alert threshold, model metrics |
| `cells.json` | H3 cells with boundary, road and traffic attributes |
| `risk_2024.png` | Greyscale image, one row per 3-hour window and one column per cell: log-scale quantised calibrated risk |
| `collisions_2024.json` | Row indices of cell-windows with an observed collision |
| `shap_top.json` | TreeSHAP group contributions for the top 0.1% cell-windows |

The files are produced by `python scripts/export_app_data.py`.
