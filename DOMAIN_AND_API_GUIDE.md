# TSLA23T V8.1 - Domain and API Guide

## Streamlit Cloud

Upload all files in this package to GitHub and deploy `app.py` as the main Streamlit file.

Required files:

```text
app.py
requirements.txt
rules_config.json
README.md
DOMAIN_AND_API_GUIDE.md
TSLA23T_User_Guide_Bilingual_V8_1.pdf
TSLA23T_User_Guide_Bilingual_V8_1.md
```

## API and data source

The app uses `yfinance` by default. No external API key is required for this version.

If you add a paid/live data API later, store keys in Streamlit Secrets, not directly in `app.py`.

Example:

```toml
MARKET_DATA_API_KEY = "your_key_here"
```

## Custom domain

You may use the default Streamlit URL or connect a custom domain through your domain provider and Streamlit Cloud settings.

## Reminder

This app is for educational technical-alert scanning only. It is not financial advice and it does not place trades.
