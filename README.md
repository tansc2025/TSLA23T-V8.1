# TSLA23T V8.1

V8.1 is improved based on the V8 requirements.

## Improvements added

1. Scanner shows price change in dollars and percentage, e.g. +$2.35 (+1.25%).
2. Stock card no longer shows MA values. It only shows RSI and MACD below price.
3. Scanner first page does not show chart or technical-analysis panels. Use the View Chart button.
4. Backtesting can test score rules:
   - Score >= threshold, suggested buy threshold = 60.
   - Score <= threshold, suggested sell/short or avoid threshold = -30.
5. Data period includes 3 months.
6. Cover page only shows the rules given.
7. BB definition improved:
   - BB Buy compares current 5-day low with previous chart-pattern low over 50 to 100 trading days.
   - BB Sell compares current 5-day high with previous chart-pattern high over 50 to 100 trading days.
   - This avoids comparing only adjacent individual candle sticks.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Disclaimer

Educational technical-alert scanner only. Not financial advice. No trade execution.
