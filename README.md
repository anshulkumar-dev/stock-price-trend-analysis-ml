# Stock Price Trend Analysis Using Technical Indicators and Machine Learning

A supervised machine-learning project that uses historical stock OHLCV data and technical indicators to classify the next available trading day's direction as **UP (1)** or **DOWN (0)**.

## Repository structure

```
stock-price-trend-analysis-ml/
├── src/
│   └── stock_analysis.py
├── dataset/
│   └── market_data_ohlcv.csv.gz.b64
├── requirements.txt
└── README.md
```

## Dataset

The dataset contains 5,020 historical end-of-day observations for 20 stock symbols. It includes the analysis fields: date, symbol, open, high, low, close, and volume. The data was collected from the Marketstack EOD API for the period 2025-11-26 to 2026-11-26.

The compressed CSV is Base64-wrapped in the repository. The analysis script decodes it automatically on first run. No API key is needed to use the included dataset.

## Methodology

1. Data quality checks: missing values, exact duplicates, duplicate symbol-date pairs, and OHLC consistency.
2. Remove missing/non-positive closing prices and OHLC-inconsistent records.
3. Identify possible IQR outliers for each stock and feature. Potential market extremes are retained rather than automatically removed.
4. Explore volume skewness with a log transformation; the original volume feature remains in the final model inputs.
5. Engineer returns, SMA (20), EMA (20), RSI (14), MACD, MACD signal, and Bollinger Bands.
6. Create the target from the next available close for each symbol: UP (1) when the next close is higher, otherwise DOWN (0).
7. Split chronologically into training and testing sets.
8. Train and compare Logistic Regression, Decision Tree, and Random Forest classifiers.
9. Generate per-stock trend predictions and BUY/SELL/HOLD demonstration signals.

## Run locally or in Colab

```bash
pip install -r requirements.txt
python src/stock_analysis.py
```

The script reads the included dataset by default. To fetch data again from Marketstack, set the environment variable `MARKETSTACK_API_KEY` before running. Never commit API keys, passwords, or other credentials.

## Limitations

The model predicts next-day direction, not an exact future share price. Market predictions are uncertain, and evaluation performance should be interpreted cautiously. BUY/SELL/HOLD outputs are educational model outputs, not financial advice.
