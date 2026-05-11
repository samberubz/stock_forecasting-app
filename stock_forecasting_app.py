"""
stock_forecasting_app.py
========================
Streamlit dashboard for the trained LSTM + TFT models.
Loads lstm_10d.pt, tft_10d.pt, tft_10d_meta.pkl from repo root.

Key schema (must match forecasting_models.py exactly):
  LSTM : 4 features [price, vol, 5d-momentum, 20d-realised-vol], predicts log-returns
  TFT  : target=log_ret, GroupNormalizer (no softplus), quantiles [0.1, 0.5, 0.9]
  Prices reconstructed as: price = last_obs * exp(cumsum(log_returns))

Tabs : 1 Forecast Summary · 2 Forecast Charts · 3 Single-Stock Backtest
Run  : streamlit run stock_forecasting_app.py
"""

# ── TWEAKABLE PARAMS (must match forecasting_models.py) ─────────────────────
HORIZON       = 10
LOOKBACK      = 60
N_FEATURES    = 4
QUANTILES     = [0.1, 0.5, 0.9]
HISTORY_DAYS  = 120          # trading days shown in Tab 1/2

LSTM_HIDDEN   = 64
LSTM_LAYERS   = 1
LSTM_DROPOUT  = 0.1

TFT_HIDDEN    = 32
TFT_HEADS     = 2
TFT_DROPOUT   = 0.1
TFT_LR        = 3e-4

TRAIN_FRAC    = 0.70
VAL_FRAC      = 0.15

SAVE_DIR      = "."

WATCHLIST = [
    "AMD","AVGO","TSM","MRVL","ASML","TXN","CRDO","ASYS","GEV","PWR",
    "ETN","VRT","NVT","D","SO","WMB","FCX","RIO","NEM","SCCO","MP","MSFT",
    "GOOGL","AMZN","ORCL","CWEB","META","DLR","EQIX","CCI","ANET","CSCO",
    "LRCX","SNPS","NXPI"
]
# ─────────────────────────────────────────────────────────────────────────────

import datetime, warnings, pickle, math, logging
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr

try:
    import lightning.pytorch as pl
except ImportError:
    import pytorch_lightning as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

warnings.filterwarnings("ignore")
for log in ("pytorch_lightning", "lightning.pytorch", "pytorch_forecasting"):
    logging.getLogger(log).setLevel(logging.ERROR)

SAVE_DIR = Path(SAVE_DIR)
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

# ─── PAGE CONFIG & DARK CSS ──────────────────────────────────────────────────
st.set_page_config(page_title="Stock Forecast Dashboard",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
html,body,[data-testid="stAppViewContainer"],[data-testid="stHeader"],
[data-testid="stToolbar"],[data-testid="stSidebar"],.main,.block-container{
    background-color:#0d0d0d!important;color:#e0e0e0!important;}
[data-testid="stTabs"] button{color:#aaa!important;background:#1a1a1a!important;
    border-bottom:2px solid #333!important;}
[data-testid="stTabs"] button[aria-selected="true"]{color:#fff!important;
    border-bottom:2px solid #00BFFF!important;}
.stButton>button{background:#1a1a2e!important;color:#00BFFF!important;
    border:1px solid #00BFFF!important;border-radius:6px;font-weight:600;
    font-size:1.05rem;padding:.55rem 1.6rem;}
.stButton>button:hover{background:#00BFFF22!important;}
[data-testid="metric-container"]{background:#161616!important;
    border:1px solid #2a2a2a!important;border-radius:8px;padding:.5rem 1rem;}
.pos{color:#2ecc71!important;font-weight:600;}
.neg{color:#e74c3c!important;font-weight:600;}
</style>""", unsafe_allow_html=True)

# ─── MODEL CLASSES & HELPERS ─────────────────────────────────────────────────
class LSTMForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(N_FEATURES, LSTM_HIDDEN, LSTM_LAYERS,
                            batch_first=True, dropout=LSTM_DROPOUT)
        self.fc   = nn.Linear(LSTM_HIDDEN, HORIZON)
    def forward(self, x):
        out,_ = self.lstm(x); return self.fc(out[:,-1,:])


def _engineer_features(price, vol):
    price = np.asarray(price).flatten(); vol = np.asarray(vol).flatten()
    log_p   = np.log(price + 1e-9)
    mom_5   = np.concatenate([np.zeros(5), log_p[5:] - log_p[:-5]])
    log_ret = np.concatenate([[0], np.diff(log_p)])
    vol_20  = pd.Series(log_ret).rolling(20, min_periods=5).std().bfill().values
    return mom_5.astype(np.float32), vol_20.astype(np.float32)


def _clean_single(raw):
    if isinstance(raw.columns, pd.MultiIndex):
        for lvl in (0, 1):
            if "Close" in raw.columns.get_level_values(lvl):
                c = raw.xs("Close",  axis=1, level=lvl)
                v = raw.xs("Volume", axis=1, level=lvl); break
        if isinstance(c, pd.DataFrame): c = c.iloc[:,0]
        if isinstance(v, pd.DataFrame): v = v.iloc[:,0]
    else:
        c, v = raw["Close"], raw["Volume"]
    df = pd.DataFrame({"Close": pd.Series(c).astype(float).values,
                       "Volume": pd.Series(v).astype(float).values},
                      index=raw.index).dropna()
    return df[df["Volume"] > 0]


def make_tft_dataset(df_long, train_cutoff):
    return TimeSeriesDataSet(
        df_long[df_long["time_idx"] <= train_cutoff],
        time_idx="time_idx", target="log_ret", group_ids=["group"],
        min_encoder_length=LOOKBACK//2, max_encoder_length=LOOKBACK,
        min_prediction_length=HORIZON,  max_prediction_length=HORIZON,
        static_categoricals=["group"],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["log_ret","value","volume_sc"],
        target_normalizer=GroupNormalizer(groups=["group"]),
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
    )


def reconstruct(last_price, log_rets):
    return np.maximum(last_price * np.exp(np.cumsum(log_rets)), 0.0).astype(np.float32)

# ─── MODEL LOADING (cached) ──────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading saved models…")
def load_models():
    ckpt = torch.load(SAVE_DIR/"lstm_10d.pt", map_location=DEVICE, weights_only=False)
    lstm = LSTMForecaster().to(DEVICE)
    lstm.load_state_dict(ckpt["model"]); lstm.eval()
    lstm_obj = {"model": lstm, "scalers": ckpt["scalers"],
                "tgt_std": float(ckpt.get("tgt_std", 1.0))}

    with open(SAVE_DIR/"tft_10d_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    training_ds = make_tft_dataset(meta["df"], meta["train_cutoff_global"])
    tft = TemporalFusionTransformer.from_dataset(
        training_ds, learning_rate=TFT_LR, hidden_size=TFT_HIDDEN,
        attention_head_size=TFT_HEADS, dropout=TFT_DROPOUT,
        hidden_continuous_size=TFT_HIDDEN//2,
        loss=QuantileLoss(quantiles=QUANTILES))
    tft.load_state_dict(torch.load(SAVE_DIR/"tft_10d.pt",
                                   map_location=DEVICE, weights_only=False))
    tft.eval()
    tft_obj = {"model": tft, "training_ds": training_ds,
               "scalers": meta["scalers"], "df": meta["df"],
               "train_cutoff_global": meta["train_cutoff_global"],
               "val_cutoff_global": meta.get("val_cutoff_global"),
               "known_tickers": set(meta["scalers"].keys())}
    return lstm_obj, tft_obj

# ─── INFERENCE HELPERS ───────────────────────────────────────────────────────
def _scalers_for(ticker, price_arr, vol_arr, known):
    """Return (sc_p, sc_v). Use saved scalers if ticker was in training."""
    if ticker in known:
        return known[ticker]["price"], known[ticker]["volume"]
    sc_p = MinMaxScaler().fit(price_arr.reshape(-1,1))
    sc_v = MinMaxScaler().fit(vol_arr.reshape(-1,1))
    return sc_p, sc_v


def lstm_forecast(lstm_obj, ticker, price_arr, vol_arr):
    """Single-pass 10-day forecast → price path of length HORIZON."""
    sc_p, sc_v = _scalers_for(ticker, price_arr, vol_arr, lstm_obj["scalers"])
    ps = sc_p.transform(price_arr.reshape(-1,1)).flatten().astype(np.float32)
    vs = sc_v.transform(vol_arr.reshape(-1,1)).flatten().astype(np.float32)
    mom, rv = _engineer_features(price_arr, vol_arr)
    win = np.stack([ps[-LOOKBACK:], vs[-LOOKBACK:],
                    mom[-LOOKBACK:], rv[-LOOKBACK:]], axis=-1)
    with torch.no_grad():
        x = torch.tensor(win[None], dtype=torch.float32, device=DEVICE)
        log_rets = lstm_obj["model"](x).cpu().numpy().flatten() * lstm_obj["tgt_std"]
    return reconstruct(float(price_arr[-1]), log_rets)


def tft_forecast(tft_obj, ticker, price_arr, vol_arr):
    """Single-pass 10-day forecast → (p10, p50, p90) price paths.
    Only valid for tickers that were in training (need group embedding)."""
    if ticker not in tft_obj["known_tickers"]:
        return None, None, None                          # TFT not applicable

    sc_p, sc_v = tft_obj["scalers"][ticker]["price"], tft_obj["scalers"][ticker]["volume"]
    ps = sc_p.transform(price_arr.reshape(-1,1)).flatten().clip(1e-6, None).astype(np.float32)
    vs = sc_v.transform(vol_arr.reshape(-1,1)).flatten().clip(1e-6, None).astype(np.float32)
    log_p   = np.log(price_arr.astype(np.float32) + 1e-9)
    log_ret = np.concatenate([[0.0], np.diff(log_p)]).astype(np.float32)
    n_enc   = min(LOOKBACK, len(price_arr))

    # Encoder rows = last n_enc observed.  Decoder rows = HORIZON placeholders
    # (pytorch-forecasting 1.7+ requires non-NaN values; the model ignores them
    # for the target and overwrites them with its predictions during forward).
    enc_ps, enc_vs, enc_lr = ps[-n_enc:], vs[-n_enc:], log_ret[-n_enc:]
    rows = []
    for i in range(n_enc):
        rows.append({"group": ticker, "time_idx": int(i),
                     "value": float(enc_ps[i]), "volume_sc": float(enc_vs[i]),
                     "log_ret": float(enc_lr[i])})
    for j in range(HORIZON):
        rows.append({"group": ticker, "time_idx": int(n_enc + j),
                     "value": float(enc_ps[-1]),     # forward-fill last observed
                     "volume_sc": float(enc_vs[-1]),
                     "log_ret": 0.0})                # neutral placeholder
    df_inf = pd.DataFrame(rows)

    try:
        pred_ds = TimeSeriesDataSet.from_dataset(
            tft_obj["training_ds"], df_inf, predict=True, stop_randomization=True)
        dl  = pred_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
        with torch.no_grad():
            for batch in dl:
                x = batch[0]
                x = {k:(v.to(DEVICE) if isinstance(v,torch.Tensor) else v)
                     for k,v in x.items()}
                out = tft_obj["model"](x)
                raw = (out.prediction if hasattr(out, "prediction") else out).cpu().numpy()[0]
                break
        last = float(price_arr[-1])
        p10 = reconstruct(last, raw[:, 0])
        p50 = reconstruct(last, raw[:, 1])
        p90 = reconstruct(last, raw[:, 2])
        # enforce ordering
        lo = np.minimum(p10, p90); hi = np.maximum(p10, p90)
        return lo, np.clip(p50, lo, hi), hi
    except Exception as e:
        st.warning(f"TFT failed for {ticker}: {e}")
        return None, None, None


def bdays(n):
    today = pd.Timestamp.today().normalize()
    out, d = [], today
    while len(out) < n:
        d += pd.offsets.BDay(1); out.append(d)
    return out

# ─── DATA DOWNLOAD ───────────────────────────────────────────────────────────
def download_recent(tickers, days=HISTORY_DAYS):
    end = pd.Timestamp.today(); start = end - pd.DateOffset(days=days*2)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True, group_by="ticker")
    out = {}
    for t in tickers:
        try:
            df = raw[t][["Close","Volume"]].dropna() if isinstance(raw.columns, pd.MultiIndex) \
                 else raw[["Close","Volume"]].dropna()
            df = df[df["Volume"] > 0].iloc[-days:]
            if len(df) >= LOOKBACK + 5: out[t] = df
        except Exception:
            continue
    return out


def download_full(ticker):
    raw = yf.download(ticker, period="max", auto_adjust=True, progress=False)
    return _clean_single(raw)

# ─── WATCHLIST FORECAST RUNNER ───────────────────────────────────────────────
def run_watchlist(lstm_obj, tft_obj):
    pb = st.progress(0, text="Downloading data…")
    data = download_recent(WATCHLIST, HISTORY_DAYS)
    pb.progress(15, text="Forecasting…")

    summary, history, forecast = [], {}, {}
    for i, tkr in enumerate(WATCHLIST):
        pb.progress(15 + int(80*i/len(WATCHLIST)), text=f"{tkr} ({i+1}/{len(WATCHLIST)})")
        if tkr not in data: continue
        df  = data[tkr]
        pa  = df["Close"].values.astype(np.float32)
        va  = df["Volume"].values.astype(np.float32)
        if len(pa) < LOOKBACK: continue

        lp = float(pa[-1])
        history[tkr]  = (df.index[-60:], pa[-60:])
        last_date     = pd.Timestamp(df.index[-1])
        axis_dates    = [last_date] + bdays(HORIZON)

        lstm_path = lstm_forecast(lstm_obj, tkr, pa, va)
        p10, p50, p90 = tft_forecast(tft_obj, tkr, pa, va)
        has_tft = p50 is not None

        forecast[tkr] = {
            "lstm":  np.concatenate([[lp], lstm_path]),
            "p10":   np.concatenate([[lp], p10]) if has_tft else None,
            "p50":   np.concatenate([[lp], p50]) if has_tft else None,
            "p90":   np.concatenate([[lp], p90]) if has_tft else None,
            "dates": axis_dates,
        }
        row = {"ticker": tkr, "last_price": round(lp, 2),
               "lstm_target":   round(float(lstm_path[-1]), 2),
               "lstm_return%":  round((lstm_path[-1] - lp)/lp*100, 2)}
        if has_tft:
            row.update({"tft_p50_target": round(float(p50[-1]), 2),
                        "tft_return%":    round((p50[-1] - lp)/lp*100, 2),
                        "tft_p10":        round(float(p10[-1]), 2),
                        "tft_p90":        round(float(p90[-1]), 2)})
        else:
            row.update({"tft_p50_target": np.nan, "tft_return%": np.nan,
                        "tft_p10": np.nan, "tft_p90": np.nan})
        summary.append(row)
    pb.progress(100, text="Done.")
    return pd.DataFrame(summary), history, forecast

# ─── BACKTEST ────────────────────────────────────────────────────────────────
def lstm_backtest(lstm_obj, ticker, price, vol, test_start):
    sc_p, sc_v = _scalers_for(ticker, price, vol, lstm_obj["scalers"])
    ps = sc_p.transform(price.reshape(-1,1)).flatten().astype(np.float32)
    vs = sc_v.transform(vol.reshape(-1,1)).flatten().astype(np.float32)
    mom, rv = _engineer_features(price, vol)
    preds10, paths, rows = [], [], []
    with torch.no_grad():
        for i in range(max(LOOKBACK, test_start), len(price) - HORIZON + 1):
            win = np.stack([ps[i-LOOKBACK:i], vs[i-LOOKBACK:i],
                            mom[i-LOOKBACK:i], rv[i-LOOKBACK:i]], -1)
            x   = torch.tensor(win[None], dtype=torch.float32, device=DEVICE)
            lr  = lstm_obj["model"](x).cpu().numpy().flatten() * lstm_obj["tgt_std"]
            p   = reconstruct(float(price[i-1]), lr)
            preds10.append(p[-1]); paths.append(p); rows.append(i)
    tgt = np.array(rows) + HORIZON - 1
    return np.array(preds10), tgt


def tft_backtest(tft_obj, ticker, price, vol, dates, test_start):
    if ticker not in tft_obj["known_tickers"]:
        return None, None, None, None
    sc_p = tft_obj["scalers"][ticker]["price"]
    sc_v = tft_obj["scalers"][ticker]["volume"]
    ps = sc_p.transform(price.reshape(-1,1)).flatten().clip(1e-6,None).astype(np.float32)
    vs = sc_v.transform(vol.reshape(-1,1)).flatten().clip(1e-6,None).astype(np.float32)
    log_p   = np.log(price.astype(np.float32) + 1e-9)
    log_ret = np.concatenate([[0.0], np.diff(log_p)]).astype(np.float32)

    rows = pd.DataFrame({
        "group": ticker, "time_idx": np.arange(len(price), dtype=int),
        "value": ps, "volume_sc": vs, "log_ret": log_ret,
    })
    try:
        pred_ds = TimeSeriesDataSet.from_dataset(
            tft_obj["training_ds"], rows, predict=False, stop_randomization=True)
        dl = pred_ds.to_dataloader(train=False, batch_size=128, num_workers=0)
        raws, idxs = [], []
        with torch.no_grad():
            for batch in dl:
                x = batch[0]
                x = {k:(v.to(DEVICE) if isinstance(v,torch.Tensor) else v)
                     for k,v in x.items()}
                o = tft_obj["model"](x)
                p = o.prediction if hasattr(o,"prediction") else o
                raws.append(p.cpu().numpy())
                idxs.append(x["decoder_time_idx"].cpu().numpy())
        raw  = np.concatenate(raws, 0)        # (N,H,3)
        didx = np.concatenate(idxs, 0)
    except Exception as e:
        st.warning(f"TFT backtest failed: {e}")
        return None, None, None, None

    p10s, p50s, p90s, tgt_rows = [], [], [], []
    for n in range(raw.shape[0]):
        t_enc = int(didx[n, 0]) - 1
        if t_enc < 0 or t_enc >= len(price): continue
        last = float(price[t_enc])
        p10s.append(last * np.exp(raw[n,:,0].cumsum())[-1])
        p50s.append(last * np.exp(raw[n,:,1].cumsum())[-1])
        p90s.append(last * np.exp(raw[n,:,2].cumsum())[-1])
        tgt_rows.append(t_enc + HORIZON)
    p10, p50, p90 = np.array(p10s), np.array(p50s), np.array(p90s)
    lo = np.minimum(p10, p90); hi = np.maximum(p10, p90)
    p50 = np.clip(p50, lo, hi)
    return lo, p50, hi, np.array(tgt_rows)

# ─── FINANCIAL METRICS ───────────────────────────────────────────────────────
def kge(o, s):
    if len(o)<2: return np.nan
    r=np.corrcoef(o,s)[0,1]; a=np.std(s)/(np.std(o)+1e-9); b=np.mean(s)/(np.mean(o)+1e-9)
    return 1 - math.sqrt((r-1)**2 + (a-1)**2 + (b-1)**2)

def metrics(actual, pred, last_obs):
    if len(actual) < 5: return {k:np.nan for k in ["KGE","RMSE","MAPE","DA","IC","HitRet"]}
    a, p, lo = np.array(actual), np.array(pred), np.array(last_obs)
    ar = (a-lo)/lo; pr = (p-lo)/lo
    return {
        "KGE":    round(kge(a,p), 3),
        "RMSE":   round(math.sqrt(np.mean((a-p)**2)), 2),
        "MAPE":   round(float(np.mean(np.abs((a-p)/(a+1e-9))))*100, 2),
        "DA":     round(float(np.mean(np.sign(pr)==np.sign(ar)))*100, 2),
        "IC":     round(float(spearmanr(pr, ar).correlation or 0), 3),
        "HitRet": round(float(np.mean(np.sign(pr)*ar))*100, 3),
    }

# ─── CHART BUILDERS ──────────────────────────────────────────────────────────
COLORS = {"actual":"#FFFFFF", "lstm":"#00BFFF", "tft":"#FFD700"}

def forecast_fig(tkr, hist_dates, hist_prices, fc):
    da = fc["dates"]
    has_tft = fc["p50"] is not None
    traces = [
        go.Scatter(x=list(hist_dates), y=list(hist_prices), mode="lines",
                   name="Observed", line=dict(color=COLORS["actual"], width=2)),
        go.Scatter(x=da, y=list(fc["lstm"]), mode="lines+markers",
                   name="LSTM 10d", line=dict(color=COLORS["lstm"], width=2, dash="dot"),
                   marker=dict(size=5)),
    ]
    if has_tft:
        traces += [
            go.Scatter(x=da, y=list(fc["p10"]), mode="lines",
                       line=dict(color="rgba(255,215,0,0)"), showlegend=False, hoverinfo="skip"),
            go.Scatter(x=da, y=list(fc["p90"]), mode="lines",
                       line=dict(color="rgba(255,215,0,0)"), fill="tonexty",
                       fillcolor="rgba(255,215,0,0.13)", name="TFT P10–P90", hoverinfo="skip"),
            go.Scatter(x=da, y=list(fc["p50"]), mode="lines+markers",
                       name="TFT P50", line=dict(color=COLORS["tft"], width=2),
                       marker=dict(size=5)),
        ]
    traces.append(go.Scatter(x=[hist_dates[-1], hist_dates[-1]],
                             y=[float(np.min(hist_prices))*.93, float(np.max(hist_prices))*1.07],
                             mode="lines", line=dict(color="#444", width=1, dash="dash"),
                             showlegend=False, hoverinfo="skip"))
    title = f"<b>{tkr}</b> — 60-Day History + 10-Day Forecast"
    if not has_tft: title += " <span style='color:#888;font-size:10px'>(TFT N/A: not in training set)</span>"
    return go.Figure(data=traces, layout=go.Layout(
        title=dict(text=title, font=dict(color="white", size=14)),
        paper_bgcolor="#0d0d0d", plot_bgcolor="#111", font=dict(color="#ccc"),
        xaxis=dict(color="#aaa", gridcolor="#222"),
        yaxis=dict(title="Price (USD)", color="#aaa", gridcolor="#222"),
        legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified", margin=dict(l=60, r=30, t=60, b=50)))


def backtest_fig(tkr, dates, actual, lstm_p, lstm_t, tft_p10, tft_p50, tft_p90, tft_t,
                 m_lstm, m_tft, test_start):
    n = len(actual)
    def fmt(m): return (f"KGE {m['KGE']:.2f} · DA {m['DA']:.1f}% · IC {m['IC']:.2f}"
                       if not np.isnan(m["KGE"]) else "n/a")
    traces = [
        go.Scatter(x=list(dates[:test_start]), y=list(actual[:test_start]),
                   name="Actual (train+val)", line=dict(color="#555", width=1)),
        go.Scatter(x=list(dates[test_start:]), y=list(actual[test_start:]),
                   name="Actual (test)", line=dict(color="#fff", width=1.5)),
    ]
    if lstm_p is not None and len(lstm_p):
        valid = lstm_t[lstm_t < n]
        traces.append(go.Scatter(x=list(dates[valid]), y=list(lstm_p[:len(valid)]),
                                 name=f"LSTM 10d  ({fmt(m_lstm)})",
                                 line=dict(color="#00BFFF", width=1.2)))
    if tft_p50 is not None and len(tft_p50):
        valid = tft_t[tft_t < n]
        tp10 = tft_p10[:len(valid)]; tp50 = tft_p50[:len(valid)]; tp90 = tft_p90[:len(valid)]
        traces += [
            go.Scatter(x=list(dates[valid]), y=list(tp10), showlegend=False,
                       line=dict(color="rgba(255,215,0,0)"), hoverinfo="skip"),
            go.Scatter(x=list(dates[valid]), y=list(tp90), name="TFT P10–P90",
                       line=dict(color="rgba(255,215,0,0)"), fill="tonexty",
                       fillcolor="rgba(255,215,0,0.12)", hoverinfo="skip"),
            go.Scatter(x=list(dates[valid]), y=list(tp50),
                       name=f"TFT P50  ({fmt(m_tft)})",
                       line=dict(color="#FFD700", width=1.5)),
        ]
    traces.append(go.Scatter(x=[dates[test_start], dates[test_start]],
                             y=[float(np.min(actual))*.93, float(np.max(actual))*1.07],
                             mode="lines", name="Test start",
                             line=dict(color="#888", width=1, dash="dash"), hoverinfo="skip"))
    return go.Figure(data=traces, layout=go.Layout(
        title=dict(text=f"<b>{tkr}</b> — Out-of-Sample Backtest", font=dict(color="white", size=14)),
        paper_bgcolor="#0d0d0d", plot_bgcolor="#111", font=dict(color="#ccc"),
        xaxis=dict(color="#aaa", gridcolor="#222",
                   rangeslider=dict(visible=True, bgcolor="#1a1a1a")),
        yaxis=dict(title="Price (USD)", color="#aaa", gridcolor="#222"),
        legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified", margin=dict(l=60, r=30, t=60, b=50)))

# ─── SUMMARY TABLE RENDER ────────────────────────────────────────────────────
def pct(v):
    if pd.isna(v): return "<span style='color:#666'>—</span>"
    cls = "pos" if v >= 0 else "neg"; sign = "+" if v >= 0 else ""
    return f'<span class="{cls}">{sign}{v:.2f}%</span>'

def render_table(df):
    pct_cols = [c for c in df.columns if "return%" in c]
    headers  = "".join(f"<th>{c.replace('_',' ')}</th>" for c in df.columns)
    rows = ""
    for _, r in df.iterrows():
        cells = f"<td><b>{r['ticker']}</b></td>"
        for c in df.columns[1:]:
            v = r[c]
            cells += (f"<td>{pct(float(v))}</td>" if c in pct_cols else
                      ("<td><span style='color:#666'>—</span></td>" if pd.isna(v)
                       else f"<td>${float(v):,.2f}</td>"))
        rows += f"<tr>{cells}</tr>"
    st.markdown(f"""<style>
    .ft{{border-collapse:collapse;width:100%;font-size:.82rem;color:#e0e0e0;}}
    .ft th{{background:#1a1a2e;color:#00BFFF;padding:6px 10px;border-bottom:1px solid #333;
           text-align:center;white-space:nowrap;}}
    .ft td{{padding:5px 10px;border-bottom:1px solid #1e1e1e;text-align:center;white-space:nowrap;}}
    .ft tr:hover td{{background:#1a1a1a;}}
    </style><div style="overflow-x:auto;"><table class="ft"><thead><tr>{headers}</tr></thead>
    <tbody>{rows}</tbody></table></div>""", unsafe_allow_html=True)

# ─── MAIN APP ────────────────────────────────────────────────────────────────
def main():
    st.markdown("""<div style='text-align:center;padding:1.2rem 0 .4rem 0;'>
    <h1 style='color:#00BFFF;font-size:2.1rem;margin:0;'>📈 Stock Forecast Dashboard</h1>
    <p style='color:#888;font-size:.9rem;margin:.3rem 0;'>LSTM · Temporal Fusion Transformer ·
    10-Business-Day Forecasts · Features: Price + Volume + Momentum + Vol</p></div>""",
    unsafe_allow_html=True)

    missing = [f for f in ["lstm_10d.pt","tft_10d.pt","tft_10d_meta.pkl"]
               if not (SAVE_DIR/f).exists()]
    if missing:
        st.error(f"❌ Missing model files: {missing}"); st.stop()
    lstm_obj, tft_obj = load_models()

    col_btn, col_ts = st.columns([2,5])
    with col_btn: run = st.button("🚀 Run Forecasts")
    with col_ts:  ts_slot = st.empty()

    if "fc_data" not in st.session_state:
        st.session_state.fc_data = None; st.session_state.fc_ts = None
    if run:
        st.session_state.fc_ts = datetime.datetime.now().strftime("%A %B %d, %Y — %H:%M:%S")
        with st.spinner(f"Forecasting {len(WATCHLIST)} stocks…"):
            st.session_state.fc_data = run_watchlist(lstm_obj, tft_obj)
        st.rerun()
    if st.session_state.fc_ts:
        ts_slot.markdown(f"<p style='color:#888;font-size:.8rem;padding-top:.6rem;'>"
                         f"⏱ Last run: {st.session_state.fc_ts}</p>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📋  Summary", "📊  Charts", "🔬  Backtest"])

    with tab1:
        if st.session_state.fc_data is None:
            st.info("Click **Run Forecasts** to populate this table.")
        else:
            summary, _, _ = st.session_state.fc_data
            st.markdown("### 10-Day Forecast Summary")
            st.markdown("<p style='color:#888;font-size:.8rem;'>TFT N/A → ticker not in training "
                       "set (no group embedding). LSTM works for any ticker.</p>", unsafe_allow_html=True)
            render_table(summary)
            st.download_button("⬇ Download CSV",
                              data=summary.to_csv(index=False).encode(),
                              file_name=f"forecast_{datetime.date.today()}.csv", mime="text/csv")

    with tab2:
        if st.session_state.fc_data is None:
            st.info("Click **Run Forecasts** to populate charts.")
        else:
            _, history, forecast = st.session_state.fc_data
            for tkr in WATCHLIST:
                if tkr not in forecast or tkr not in history: continue
                hd, hp = history[tkr]
                st.plotly_chart(forecast_fig(tkr, hd, hp, forecast[tkr]),
                                use_container_width=True, config={"scrollZoom": True})
                st.markdown("<hr style='border-color:#1e1e1e;'>", unsafe_allow_html=True)

    with tab3:
        st.markdown("### Single-Stock Out-of-Sample Backtest")
        col_a, col_b = st.columns([2,1])
        with col_a: bt_t = st.text_input("Ticker", value="AAPL").upper().strip()
        with col_b: bt_go = st.button("🔍 Run Backtest")

        if "bt" not in st.session_state: st.session_state.bt = None

        if bt_go and bt_t:
            with st.spinner(f"Downloading {bt_t}…"):
                df = download_full(bt_t)
            if len(df) < LOOKBACK + HORIZON + 50:
                st.error(f"Not enough data for {bt_t}.")
            else:
                pa = df["Close"].values.astype(np.float32)
                va = df["Volume"].values.astype(np.float32)
                dates = df.index.to_numpy()
                # use saved val_cutoff if applicable, else recompute
                val_cut = tft_obj.get("val_cutoff_global")
                test_start = (val_cut if val_cut and val_cut < len(pa)
                              else int(len(pa) * (TRAIN_FRAC + VAL_FRAC)))
                yrs = round(len(pa)/252, 1); n_test = len(pa) - test_start
                st.info(f"{bt_t}: {len(pa):,} days ≈ {yrs} yr · test = {n_test} days "
                        f"(from {pd.Timestamp(dates[test_start]).date()})")

                with st.spinner("LSTM walk-forward…"):
                    lstm_p, lstm_t = lstm_backtest(lstm_obj, bt_t, pa, va, test_start)
                with st.spinner("TFT walk-forward…"):
                    tft_p10, tft_p50, tft_p90, tft_t = tft_backtest(
                        tft_obj, bt_t, pa, va, dates, test_start)

                # metrics: last_obs for each pred = price[target_idx - HORIZON]
                def last_obs_for(t_idx):
                    src = np.clip(t_idx - HORIZON, 0, len(pa)-1); return pa[src]
                m_lstm = metrics(pa[lstm_t[lstm_t<len(pa)]], lstm_p[:sum(lstm_t<len(pa))],
                                 last_obs_for(lstm_t[lstm_t<len(pa)]))
                if tft_p50 is not None:
                    valid = tft_t[tft_t<len(pa)]
                    m_tft = metrics(pa[valid], tft_p50[:len(valid)], last_obs_for(valid))
                else:
                    m_tft = {k:np.nan for k in ["KGE","RMSE","MAPE","DA","IC","HitRet"]}

                st.session_state.bt = {"ticker": bt_t, "dates": dates, "actual": pa,
                    "lstm_p": lstm_p, "lstm_t": lstm_t,
                    "tft_p10": tft_p10, "tft_p50": tft_p50, "tft_p90": tft_p90, "tft_t": tft_t,
                    "m_lstm": m_lstm, "m_tft": m_tft, "test_start": test_start}
                st.rerun()

        if st.session_state.bt:
            d = st.session_state.bt
            c = st.columns(6)
            c[0].metric("LSTM KGE",  f"{d['m_lstm']['KGE']:.3f}")
            c[1].metric("LSTM DA",   f"{d['m_lstm']['DA']:.1f}%")
            c[2].metric("LSTM IC",   f"{d['m_lstm']['IC']:.3f}")
            c[3].metric("TFT KGE",   f"{d['m_tft']['KGE']:.3f}")
            c[4].metric("TFT DA",    f"{d['m_tft']['DA']:.1f}%")
            c[5].metric("TFT IC",    f"{d['m_tft']['IC']:.3f}")
            st.plotly_chart(backtest_fig(d["ticker"], d["dates"], d["actual"],
                d["lstm_p"], d["lstm_t"], d["tft_p10"], d["tft_p50"], d["tft_p90"], d["tft_t"],
                d["m_lstm"], d["m_tft"], d["test_start"]),
                use_container_width=True, config={"scrollZoom": True})

if __name__ == "__main__":
    main()
