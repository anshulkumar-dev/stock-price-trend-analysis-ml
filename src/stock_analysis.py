"""Stock Price Trend Analysis Using Technical Indicators and Machine Learning.

Run from the repository root. The included compressed dataset is used by default.
Set MARKETSTACK_API_KEY only when you want to fetch the data again from Marketstack.
"""
from pathlib import Path
import os
import time

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

SYMBOLS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "TSLA", "JPM", "KO", "NKE",
    "BABA", "TSM", "SONY", "TM", "INFY",
    "HDB", "SAP", "BP", "NVS", "SHOP",
]
DATA_PATH = Path("dataset/market_data_ohlcv.csv.gz")
DATE_FROM = "2025-11-26"
DATE_TO = "2026-11-26"


def fetch_marketstack_data(api_key: str) -> pd.DataFrame:
    """Fetch EOD data for the project's 20 symbols."""
    url = "https://api.marketstack.com/v2/eod"
    rows = []
    for symbol in SYMBOLS:
        params = {
            "access_key": api_key,
            "symbols": symbol,
            "date_from": DATE_FROM,
            "date_to": DATE_TO,
            "limit": 1000,
            "sort": "ASC",
        }
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        result = response.json()
        if "error" in result:
            raise RuntimeError(f"Marketstack error for {symbol}: {result['error']}")
        rows.extend(result.get("data", []))
        print(f"{symbol}: {len(result.get('data', []))} records")
        time.sleep(0.1)
    return pd.DataFrame(rows)


def load_data() -> pd.DataFrame:
    api_key = os.getenv("MARKETSTACK_API_KEY")
    if api_key:
        raw = fetch_marketstack_data(api_key)
    else:
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                f"Dataset not found at {DATA_PATH}. Run from repository root."
            )
        raw = pd.read_csv(DATA_PATH)
    required = ["date", "symbol", "open", "high", "low", "close", "volume"]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return raw[required].copy()


def main() -> None:
    df_raw = load_data()
    print("Raw dataset shape:", df_raw.shape)
    print("Stocks:", df_raw["symbol"].nunique())
    print("Missing values before cleaning:\n", df_raw.isna().sum())
    print("Exact duplicates:", df_raw.duplicated().sum())
    print("Duplicate symbol-date pairs:",
          df_raw.duplicated(subset=["symbol", "date"]).sum())

    df = df_raw.dropna(subset=["close"]).copy()
    df = df[df["close"] > 0].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Validate OHLC relationships and remove the flagged inconsistent rows.
    invalid_ohlc = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"])
    )
    print("OHLC validation records flagged:", int(invalid_ohlc.sum()))
    df = df.loc[~invalid_ohlc].copy()
    print("Rows after cleaning:", len(df))

    # IQR analysis is diagnostic; potential market extremes are not removed.
    numeric_cols = ["open", "high", "low", "close", "volume"]
    outlier_counts = {}
    for col in numeric_cols:
        count = 0
        for _, group in df.groupby("symbol"):
            q1, q3 = group[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            count += int(((group[col] < q1 - 1.5 * iqr) |
                          (group[col] > q3 + 1.5 * iqr)).sum())
        outlier_counts[col] = count
    print("IQR potential outliers by feature:", outlier_counts)

    # Exploratory volume transformation; original volume remains in model inputs.
    df["log_volume"] = np.log1p(df["volume"])
    print("Volume skewness:", df["volume"].skew())
    print("Log-volume skewness:", df["log_volume"].skew())

    # Technical indicators are calculated independently for each stock.
    by_stock = df.groupby("symbol")["close"]
    df["returns"] = by_stock.pct_change() * 100
    df["SMA_20"] = by_stock.transform(lambda s: s.rolling(20).mean())
    df["EMA_20"] = by_stock.transform(
        lambda s: s.ewm(span=20, adjust=False).mean()
    )

    delta = by_stock.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.groupby(df["symbol"]).transform(
        lambda s: s.rolling(14).mean()
    )
    avg_loss = loss.groupby(df["symbol"]).transform(
        lambda s: s.rolling(14).mean()
    )
    rs = avg_gain / avg_loss
    df["RSI_14"] = 100 - (100 / (1 + rs))

    ema12 = by_stock.transform(lambda s: s.ewm(span=12, adjust=False).mean())
    ema26 = by_stock.transform(lambda s: s.ewm(span=26, adjust=False).mean())
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df.groupby("symbol")["MACD"].transform(
        lambda s: s.ewm(span=9, adjust=False).mean()
    )
    df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]

    df["BB_Middle"] = by_stock.transform(lambda s: s.rolling(20).mean())
    rolling_std = by_stock.transform(lambda s: s.rolling(20).std())
    df["BB_Upper"] = df["BB_Middle"] + 2 * rolling_std
    df["BB_Lower"] = df["BB_Middle"] - 2 * rolling_std

    feature_cols = [
        "open", "high", "low", "close", "volume",
        "returns", "SMA_20", "EMA_20", "RSI_14",
        "MACD", "MACD_Signal", "BB_Upper", "BB_Middle", "BB_Lower",
    ]
    print("Missing values in model features:\n",
          df[feature_cols].isna().sum())
    model_df = df.dropna(subset=feature_cols).copy()

    model_df = model_df.sort_values(["symbol", "date"])
    model_df["Next_Close"] = model_df.groupby("symbol")["close"].shift(-1)
    model_df = model_df.dropna(subset=["Next_Close"]).copy()
    model_df["Target"] = (
        model_df["Next_Close"] > model_df["close"]
    ).astype(int)

    # Chronological 80/20 split using distinct dates.
    model_df = model_df.sort_values(["date", "symbol"]).copy()
    dates = sorted(model_df["date"].unique())
    cutoff = dates[int(len(dates) * 0.8)]
    train_mask = model_df["date"] <= cutoff
    test_mask = model_df["date"] > cutoff
    X_train = model_df.loc[train_mask, feature_cols]
    X_test = model_df.loc[test_mask, feature_cols]
    y_train = model_df.loc[train_mask, "Target"]
    y_test = model_df.loc[test_mask, "Target"]
    print("Train:", X_train.shape, "Test:", X_test.shape, "Cutoff:", cutoff)

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1 Score": f1_score(y_test, pred, zero_division=0),
        })
        print(f"\n{name}\n",
              classification_report(
                  y_test, pred, target_names=["DOWN", "UP"],
                  zero_division=0
              ))
        print("Confusion matrix:\n", confusion_matrix(y_test, pred))

    results_df = pd.DataFrame(results).sort_values(
        "Accuracy", ascending=False
    )
    print("\nModel comparison:\n", results_df.to_string(index=False))

    # Match the project's final implementation: Decision Tree predictions.
    best_model = models["Decision Tree"]
    latest_data = (
        df.dropna(subset=feature_cols)
          .sort_values("date")
          .groupby("symbol")
          .tail(1)
          .copy()
    )
    probs = best_model.predict_proba(latest_data[feature_cols])
    up_index = list(best_model.classes_).index(1)
    up_probability = probs[:, up_index]
    predicted = best_model.predict(latest_data[feature_cols])
    signals = [
        "BUY" if p >= 0.60 else "SELL" if p <= 0.40 else "HOLD"
        for p in up_probability
    ]
    final_results = pd.DataFrame({
        "Stock": latest_data["symbol"].values,
        "Date": latest_data["date"].values,
        "Predicted Trend": ["UP" if p == 1 else "DOWN" for p in predicted],
        "UP Probability (%)": (up_probability * 100).round(2),
        "Signal": signals,
    })
    print("\nFinal predictions:\n", final_results.to_string(index=False))
    final_results.to_csv("final_stock_predictions.csv", index=False)
    print("\nSaved final_stock_predictions.csv")


if __name__ == "__main__":
    main()
