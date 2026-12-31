"""Air Quality Forecasting: predict tomorrow's average PM2.5."""
import io, os, urllib.request, zipfile
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = "beijing_pm25.csv"
URL = "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip"


def load_data():
    if not os.path.exists(DATA):
        print("Downloading dataset from UCI...")
        raw = urllib.request.urlopen(URL, timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with open(DATA, "wb") as f:
            f.write(z.read(name))
    df = pd.read_csv(DATA)
    df.index = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df


def make_features(df):
    daily = df.resample("D").agg({"pm2.5": "mean", "DEWP": "mean", "TEMP": "mean",
                                  "PRES": "mean", "Iws": "mean", "Is": "max", "Ir": "max"})
    X = daily.copy()                                   # today's values
    for lag in (1, 2, 6):
        X[f"pm_lag{lag}"] = daily["pm2.5"].shift(lag)  # earlier days
    for w in (3, 7):
        X[f"pm_mean{w}"] = daily["pm2.5"].rolling(w, min_periods=1).mean()
    angle = 2 * np.pi * X.index.dayofyear / 365.25     # season
    X["sin_day"], X["cos_day"] = np.sin(angle), np.cos(angle)
    y = daily["pm2.5"].shift(-1).rename("target")      # tomorrow
    data = X.join(y).dropna()
    return data.drop(columns="target"), data["target"]


def scores(y, pred):
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": np.sqrt(mean_squared_error(y, pred)),
            "R2": r2_score(y, pred)}


def main():
    X, y = make_features(load_data())
    # split by time, never randomly: train on the past, test on the final year
    cut = X.index.max() - pd.DateOffset(years=1)
    train, test = X.index < cut, X.index > cut    # the cut day is left out
    models = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                               random_state=42),
        "Gradient Boosting": HistGradientBoostingRegressor(
            learning_rate=0.03, max_iter=200, random_state=42),
    }
    cv = TimeSeriesSplit(5, gap=1)
    rows = {"Baseline (same as today)": {"cv_MAE": np.nan,
                                         **scores(y[test], X.loc[test, "pm2.5"])}}
    preds = {}
    for name, m in models.items():
        cv_mae = -cross_val_score(m, X[train], y[train], cv=cv,
                                  scoring="neg_mean_absolute_error").mean()
        preds[name] = m.fit(X[train], y[train]).predict(X[test])
        rows[name] = {"cv_MAE": cv_mae, **scores(y[test], preds[name])}
    table = pd.DataFrame(rows).T.round(2)
    best = table.loc[list(models), "cv_MAE"].idxmin()   # chosen without test data
    print(table, "\nBest model:", best)
    table.to_csv("results.csv")

    plt.figure(figsize=(12, 4))
    days = y[test].index + pd.Timedelta(days=1)
    plt.plot(days, y[test].values, label="Actual")
    plt.plot(days, preds[best], label="Forecast")
    plt.ylabel("PM2.5 (µg/m³)"); plt.title(best); plt.legend()
    plt.tight_layout(); plt.savefig("forecast.png"); plt.close()
    joblib.dump({"model": models[best], "test_start": X[test].index.min()}, "model.joblib")
    print("Saved results.csv, forecast.png, model.joblib")


if __name__ == "__main__":
    main()
