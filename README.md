# Stock Price Trend Analysis Using Technical Indicators and Machine Learning

Project repository for a supervised binary-classification workflow that uses historical stock OHLCV data and technical indicators to predict next-trading-day direction (UP/DOWN).

## Repository contents

- `notebooks/stock_analysis.ipynb` — complete Google Colab notebook.
- `dataset/raw_stock_dataset.csv` — collected raw dataset.
- `requirements.txt` — Python dependencies.

## Workflow

1. Collect end-of-day market data for 20 stock symbols using Marketstack.
2. Inspect missing values, duplicates, OHLC consistency, and potential IQR outliers.
3. Perform exploratory data analysis and engineer returns, SMA, EMA, RSI, MACD, and Bollinger Band features.
4. Create the target from the next available close per symbol: UP (1) or DOWN (0).
5. Split chronologically and train Logistic Regression, Decision Tree, and Random Forest classifiers.
6. Evaluate with classification metrics and produce per-symbol trend signals.

## Run

Open `notebooks/stock_analysis.ipynb` in Google Colab. The notebook reads the Marketstack API key from Colab Secrets using the key name `MARKETSTACK_API_KEY`. Add your own key to Colab Secrets before running API collection cells. Do not commit API keys or credentials.

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Notes

This is an academic project. It predicts the next trading day's direction, not an exact share price. BUY/SELL/HOLD outputs are model-generated demonstrations and are not financial advice. Performance should be interpreted cautiously.
