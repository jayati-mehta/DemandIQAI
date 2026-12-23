# Synthetic evaluation evidence

All three bundled SKUs were evaluated with the same prespecified 28-day horizon, three chronological validation folds, and model settings. Tests ran successfully using Python, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0. Five unittest cases passed. The Streamlit page passed syntax compilation but was not runtime-tested in this environment.

| SKU | Selected model | Test MAE | Baseline MAE |
| --- | --- | ---: | ---: |
| SKU1 | Random forest | 3.838 | 3.464 |
| SKU2 | Gradient boosting | 4.611 | 5.286 |
| SKU3 | Gradient boosting | 4.252 | 5.143 |

The selected ML model did not beat the baseline on SKU1. No real retail or competition performance is established. JSON files contain fold dates and metrics; forecast CSVs are generated after evaluation, using the full synthetic series.
