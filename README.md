# DemandIQ AI - Predicting Retail Sales

AI-powered retail sales forecasting and inventory decision support using Python, machine learning and chronological time-series evaluation.

## What it does
- Forecasts daily demand for three products with a random forest and calendar features.
- Compares against a weekly seasonal baseline on the final 28 days, without training on that holdout.
- Calculates safety stock and reorder points from lead time and residual uncertainty.
- Provides an interactive dashboard, forecast chart and CSV export.

## Quick start
```bash
python -m pip install -r requirements.txt
streamlit run app.py
pytest -q
```

## Explore the dashboard

Choose a product and adjust forecast days, supplier lead time and available inventory in the sidebar. The planner compares stock on hand with the calculated reorder point, shows actual and predicted sales in one chart and explains the forecast error measures. Export the displayed forecast as CSV. The AI Model Lab offers a separate comparison of validation errors, final test performance and a forecast from the selected model.

The dashboard also includes automated Streamlit interaction tests. Run the full suite with `python -m pytest -q`.

## Data and methodology
The bundled CSV contains 365 days for three fictional SKUs (1,095 rows), generated with seed 42, weekly and annual seasonality, drift and random noise. It contains no real retailer records. The dashboard reports MAE, RMSE and WAPE computed at runtime, not invented results. After evaluation the model is refitted on all observations.

Safety stock assumes independent daily forecast errors and a normal approximation (z = 1.645). Suggested order restores inventory to the reorder point; it is not a full economic order quantity optimizer. Random forests cannot reliably extrapolate trends. Real deployment requires stockout correction, rolling backtests, supplier variability and cost constraints.

## Layout
- `model.py`: data, forecasting and inventory logic
- `app.py`: Streamlit dashboard
- `data/sales.csv`: synthetic dataset
- `test_model.py`: automated tests
- `.github/workflows/ci.yml`: continuous integration

## Docker
```bash
docker build -t demandiq .
docker run --rm -p 8501:8501 demandiq
```


## AI research track: model selection and Kaggle

The AI Model Lab (sidebar page in the Streamlit app) and `ai_forecast.py` extend the original dashboard into a reproducible forecasting experiment:

- Two trained supervised ML models: random forest and histogram gradient boosting.
- Seven-day seasonal-naive baseline, allowed to win if it performs better.
- Calendar, lagged demand and rolling-mean features; each feature uses only history available at forecast time.
- Three chronological validation folds with recursive 28-day forecasts; select by average validation MAE.
- One separate final 28-day test block; compare only the selected model with the baseline.
- MAE, RMSE, WAPE (undefined for zero total sales) and RMSLE; no assumed accuracy.
- Refitting after evaluation to generate a future forecast.

Run the research track on the bundled demonstration data:

```bash
python ai_forecast.py --sku SKU1 --output evaluation.json
python -m unittest -v test_ai_forecast
```

### Real-data experiment (Kaggle)

Use the official [Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) competition's `train.csv` (Corporación Favorita grocery sales). Review and accept Kaggle's data-access conditions yourself; download the file locally and do not commit it.

```bash
python ai_forecast.py --favorita /path/to/train.csv --store 1 --family "GROCERY I" --output favorita-evaluation.json
```

This is a single store/product-family experiment, not a leaderboard submission. It predicts observed sales, not unconstrained demand; stockout data are absent. Missing dates are not silently filled as zeros; the adapter uses the latest contiguous segment and needs at least 196 days. Promotion values are intentionally excluded because future promotion availability must be justified. No real-data metrics are claimed until a local Kaggle run is performed.

See [AI study guide](docs/AI_STUDY.md) for practical exercises and [evidence](evidence/) for the bundled synthetic evaluation reports.
