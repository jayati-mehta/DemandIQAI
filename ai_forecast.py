"""Leakage-controlled rolling-origin ML forecasting for a single daily series."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

HORIZON = 28
LAGS = (1, 7, 14, 28)
MODELS = ("random_forest", "gradient_boosting", "seasonal_naive")


def validate(series):
    series = series[["date", "units"]].copy()
    series["date"] = pd.to_datetime(series.date, errors="raise")
    series["units"] = pd.to_numeric(series.units, errors="raise")
    series = series.sort_values("date").reset_index(drop=True)
    if series.date.isna().any() or series.date.duplicated().any():
        raise ValueError("Dates must be present and unique")
    if not np.isfinite(series.units).all() or (series.units < 0).any():
        raise ValueError("Sales must be finite and nonnegative")
    if not series.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError("Daily observations must be contiguous; missing dates are not zero sales")
    if len(series) < 196:
        raise ValueError("Need at least 196 consecutive days")
    return series


def load_favorita(path, store, family):
    """Read one store/family without redistributing competition data."""
    chunks = []
    for chunk in pd.read_csv(path, usecols=["date", "store_nbr", "family", "sales"], chunksize=100000):
        rows = chunk.loc[(chunk.store_nbr == store) & (chunk.family == family), ["date", "sales"]]
        if not rows.empty:
            chunks.append(rows)
    if not chunks:
        raise ValueError("No matching store and family")
    data = pd.concat(chunks).rename(columns={"sales": "units"})
    data["date"] = pd.to_datetime(data.date)
    data = data.sort_values("date")
    if data.date.duplicated().any() or data.date.isna().any():
        raise ValueError("Duplicate or missing date in source")
    # Use latest consecutive segment; never assume unobserved dates mean zero.
    breaks = data.date.diff().iloc[1:].ne(pd.Timedelta(days=1))
    if breaks.any():
        last_gap = breaks.to_numpy().nonzero()[0][-1] + 1
        data = data.iloc[last_gap:]
    return validate(data)


def feature_row(date, history):
    """All demand features precede the prediction date."""
    return [date.dayofweek, date.month, np.sin(2*np.pi*date.dayofyear/365.25),
            np.cos(2*np.pi*date.dayofyear/365.25),
            *[history[-lag] for lag in LAGS],
            np.mean(history[-7:]), np.mean(history[-28:])]


def fit_predict(train, horizon, name):
    """Recursive fixed-origin forecast; actual future sales never enter features."""
    values = train.units.to_numpy(dtype=float)
    if name == "seasonal_naive":
        return np.resize(values[-7:], horizon)
    models = {
        "random_forest": RandomForestRegressor(n_estimators=80, min_samples_leaf=3, random_state=42, n_jobs=1),
        "gradient_boosting": HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                                                           min_samples_leaf=10, random_state=42),
    }
    model = models[name]
    x = [feature_row(train.date.iloc[i], values[:i]) for i in range(28, len(values))]
    model.fit(x, values[28:])
    history = values.tolist()
    for day in pd.date_range(train.date.iloc[-1] + pd.Timedelta(days=1), periods=horizon):
        prediction = max(0., float(model.predict([feature_row(day, history)])[0]))
        history.append(prediction)
    return np.array(history[-horizon:])


def metrics(actual, predicted):
    err = np.asarray(actual) - predicted
    total = np.sum(actual)
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err**2))),
            "WAPE": float(np.sum(np.abs(err))/total) if total > 0 else None,
            "RMSLE": float(np.sqrt(np.mean((np.log1p(actual)-np.log1p(predicted))**2)))}


def evaluate(series):
    """Three validation blocks select a model; final 28 days are untouched until selection."""
    data = validate(series)
    n = len(data)
    holdout = n-HORIZON
    folds = []
    for start in range(holdout-3*HORIZON, holdout, HORIZON):
        train, valid = data.iloc[:start], data.iloc[start:start+HORIZON]
        scores = {name: metrics(valid.units.to_numpy(), fit_predict(train, HORIZON, name))
                  for name in MODELS}
        folds.append({"train_end": str(train.date.iloc[-1].date()),
                      "validation_start": str(valid.date.iloc[0].date()),
                      "validation_end": str(valid.date.iloc[-1].date()), "scores": scores})
    average = {name: float(np.mean([f["scores"][name]["MAE"] for f in folds])) for name in MODELS}
    winner = min(MODELS, key=lambda name: average[name])
    train, test = data.iloc[:holdout], data.iloc[holdout:]
    tested = list(dict.fromkeys([winner, "seasonal_naive"]))
    final = {name: metrics(test.units.to_numpy(), fit_predict(train, HORIZON, name)) for name in tested}
    return {"observations": n, "start_date": str(data.date.iloc[0].date()),
            "end_date": str(data.date.iloc[-1].date()), "validation_folds": folds,
            "mean_validation_MAE": average, "selected_model": winner,
            "test_start": str(test.date.iloc[0].date()), "test_end": str(test.date.iloc[-1].date()),
            "test_metrics": final}


def run(series):
    data = validate(series)
    report = evaluate(data)
    predictions = fit_predict(data, HORIZON, report["selected_model"])
    future = pd.DataFrame({"date": pd.date_range(data.date.iloc[-1]+pd.Timedelta(days=1), periods=HORIZON),
                           "forecast": predictions})
    return report, future


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--favorita", type=Path, help="Local Kaggle train.csv (not bundled)")
    parser.add_argument("--store", type=int, default=1)
    parser.add_argument("--family", default="GROCERY I")
    parser.add_argument("--sku", default="SKU1")
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()
    if args.favorita:
        series = load_favorita(args.favorita, args.store, args.family)
        source = {"type": "Kaggle Favorita", "store": args.store, "family": args.family}
    else:
        data = pd.read_csv(Path(__file__).parent / "data/sales.csv")
        series = data[data.sku == args.sku]
        source = {"type": "synthetic demo", "sku": args.sku}
    report, future = run(series)
    report["source"] = source
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    future.to_csv(args.output.with_suffix(".forecast.csv"), index=False)
    print(json.dumps({"source": source, "selected_model": report["selected_model"],
                      "test_metrics": report["test_metrics"]}, indent=2))

if __name__ == "__main__":
    main()
