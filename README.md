# Stock Forecasting App

10-business-day stock-price forecasting using two complementary deep-learning models:

- **LSTM** — point forecast, predicts log-returns from price/volume/momentum/realised-vol
- **TFT** (Temporal Fusion Transformer) — distributional forecast with P10/P50/P90 quantile bands

Forecasts are presented in a 3-tab Streamlit dashboard: watchlist summary, per-stock charts, and single-stock walk-forward backtest.

## Files

| File | Purpose |
|---|---|
| `forecasting_models.py` | Training script — produces the three model files below. Run locally once. |
| `stock_forecasting_app.py` | The Streamlit app. Deploys to Streamlit Cloud. |
| `lstm_10d.pt` | LSTM weights + scalers + target std |
| `tft_10d.pt` | TFT weights |
| `tft_10d_meta.pkl` | TFT scalers, pooled training frame, train/val cutoffs |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run stock_forecasting_app.py
```

The three model files must sit alongside `stock_forecasting_app.py` (repo root).

## Deploy to Streamlit Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), point to this repo, main file = `stock_forecasting_app.py`.
3. If `tft_10d.pt` is over 25 MB, use [Git LFS](https://git-lfs.com): `git lfs track "*.pt"` then `git lfs track "*.pkl"`, commit `.gitattributes`, push.

## Retraining

Edit the `# TWEAKABLE PARAMS` block at the top of `forecasting_models.py`, then:

```bash
python forecasting_models.py
```

Loading is granular — keep `lstm_10d.pt` to skip LSTM retraining; delete `tft_10d.pt` and `tft_10d_meta.pkl` to force only TFT retraining. Set `RESUME = False` to retrain everything.

## Caveats

- **TFT predicts only for tickers in its training set** (60 sector-stratified SP500 names). For watchlist tickers outside that set, the TFT column shows "—". The LSTM works for any ticker.
- **At horizon 10, predictions visually appear ~10 days lagged behind actual**. This is *not* a date-alignment bug — it's the model behaving as a smoothed persistence baseline (the math-optimal response to a low signal-to-noise environment).
- **10-day equity-return prediction is genuinely hard.** Realistic out-of-sample skill: KGE ~0.95, Directional Accuracy 51–56%, Information Coefficient 0.03–0.10.
