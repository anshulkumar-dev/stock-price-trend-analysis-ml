# Stock Price Trend Analysis Using Technical Indicators and Machine Learning

This academic project uses **supervised machine learning (binary classification)** to predict whether the next available trading day's closing price will be **UP (1)** or **DOWN (0)** from historical stock data and technical indicators.

## Repository contents

- `notebooks/stock_analysis.ipynb` — submitted Google Colab notebook. The exposed API key is removed; API collection reads a key from Colab Secrets.
- `dataset/raw_stock_dataset.csv` — raw Marketstack dataset (5,020 rows across 20 stock symbols).
- `requirements.txt` — Python dependencies.

## Workflow

1. Load historical end-of-day data for 20 stock symbols.
2. Check missing values, duplicates, and OHLC consistency.
3. Identify potential IQR outliers; retain potential market extremes rather than automatically removing them.
4. Explore the data and volume skewness.
5. Engineer returns, SMA (20), EMA (20), RSI (14), MACD, MACD signal, and Bollinger Bands.
6. Create labelled UP/DOWN targets from the next available close for each stock.
7. Split chronologically into training and test sets.
8. Train and evaluate Logistic Regression, Decision Tree, and Random Forest classifiers.
9. Generate per-stock trend predictions and BUY/SELL/HOLD demonstration signals.

## Run the notebook

Open `notebooks/stock_analysis.ipynb` in Google Colab and run cells in order. Install dependencies with:

```bash
pip install -r requirements.txt
```

For fresh API collection, add your own Marketstack API key to Colab Secrets with the name `MARKETSTACK_API_KEY`. Do not paste API keys or credentials into source files or commit them to GitHub. The supplied CSV can be used without making another API request.

## Limitations

The model predicts next-day direction, not an exact future price. Its outputs are educational and are not financial advice. Predictive performance is limited and should be interpreted cautiously.
