
import os, math, json
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

APP_VERSION = "V8.1"
DEVELOPER = "TSLA23T"
DISCLAIMER_EN = "Educational technical-alert scanner only. Not financial advice. No trade execution. Verify all signals manually."
DISCLAIMER_ZH = "此系統只作技術分析提示及學習用途，不是投資建議，不會自動下單。所有訊號請自行覆核。"

DEFAULT_RULES_CONFIG = {
    "bb_tolerance_pct": 3.0,
    "bb_min_lookback_days": 50,
    "bb_max_lookback_days": 100,
    "bb_current_window_days": 5,
    "gap_threshold_pct": 1.0,
    "high_volume_mult": 1.5,
    "super_high_volume_mult": 2.5,
    "buy_score_threshold": 60,
    "sell_score_threshold": -30,
    "scores": {
        "Gap_Up": 15,
        "High_Volume_Gap_Up": 25,
        "Super_High_Volume_Gap_Up": 35,
        "Gap_Down": -15,
        "High_Volume_Gap_Down": -25,
        "BB_Buy": 20,
        "BB_Sell": -20,
        "RSI_Divergence": 16,
        "MACD_Divergence": 16,
        "Pocket_Pivot": 22,
        "MA_5_10_20_UP": 12,
        "MA_5_10_20_DOWN": -12,
        "Relative_Strength": 8,
        "Relative_Weakness": -8,
        "MACD_Above_Zero": 5,
        "MACD_Below_Zero": -5
    }
}

@st.cache_data(ttl=30)
def load_rules_config(path="rules_config.json"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        cfg = DEFAULT_RULES_CONFIG.copy()
        cfg.update({k: v for k, v in user_cfg.items() if k != "scores"})
        cfg["scores"] = DEFAULT_RULES_CONFIG["scores"].copy()
        cfg["scores"].update(user_cfg.get("scores", {}))
        return cfg
    except Exception:
        return DEFAULT_RULES_CONFIG

RULES_CONFIG = load_rules_config()

def rule_score(key, default=0):
    return RULES_CONFIG.get("scores", {}).get(key, default)

if "page" not in st.session_state:
    st.session_state.page = "Cover"
if "lang" not in st.session_state:
    st.session_state.lang = "中文"
if "selected_ticker" not in st.session_state:
    st.session_state.selected_ticker = "TSLA"
if "scanner_results" not in st.session_state:
    st.session_state.scanner_results = None

st.set_page_config(page_title=f"TSLA23T {APP_VERSION}", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;600;700;900&display=swap');
:root {--bg:#05080f;--panel:#08111f;--cyan:#7ac9ff;--gold:#f6c72d;--green:#00d77a;--red:#ff255b;--text:#d6e4ef;--muted:#7394ad;}
.stApp {background:linear-gradient(180deg,#05080f 0%,#02050a 100%); color:var(--text);}
section[data-testid="stSidebar"] {background:#05080f;border-right:1px solid rgba(47,125,168,.35);}
.main-card {background:rgba(7,13,24,.92);border:1px solid rgba(122,201,255,.22);border-radius:20px;padding:16px;margin:10px 0;box-shadow:0 0 22px rgba(0,0,0,.24);}
.stock-title {font-size:24px;font-weight:800;color:#f6c72d;letter-spacing:1px;}
.price-big {font-size:30px;font-weight:900;color:#ffffff;}
.green {color:#00d77a;font-weight:800;}.red {color:#ff255b;font-weight:800;}.muted {color:#7394ad;}.signal {display:inline-block;border-radius:999px;padding:4px 10px;margin:3px;border:1px solid rgba(122,201,255,.25);background:rgba(255,255,255,.04);}
.rulebox {background:rgba(246,199,45,.08);border:1px solid rgba(246,199,45,.35);border-radius:18px;padding:18px;margin:10px 0;}
.small-note {font-size:13px;color:#9bb5c9;}
</style>
""", unsafe_allow_html=True)

# ----------------------
# Indicators and data
# ----------------------
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100/(1+rs))

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for ma in [5,10,20,50,60,240]:
        df[f"MA{ma}"] = df["Close"].rolling(ma).mean()
    for ema in [8,21,55]:
        df[f"EMA{ema}"] = df["Close"].ewm(span=ema, adjust=False).mean()
    df["RSI14"] = rsi(df["Close"],14)
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12-ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"]-df["MACD_signal"]
    df["Volume20"] = df["Volume"].rolling(20).mean()
    return df

@st.cache_data(ttl=60)
def download_data(ticker, period="2y", interval="1d"):
    try:
        df = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df = df.dropna(how="all")
        if df.empty:
            return df
        df.index = pd.to_datetime(df.index)
        return add_indicators(df)
    except Exception:
        return pd.DataFrame()

def make_chart_timeframe(df, timeframe):
    if df.empty:
        return df
    if timeframe == "Weekly":
        w = pd.DataFrame({
            "Open":df["Open"].resample("W-FRI").first(),
            "High":df["High"].resample("W-FRI").max(),
            "Low":df["Low"].resample("W-FRI").min(),
            "Close":df["Close"].resample("W-FRI").last(),
            "Volume":df["Volume"].resample("W-FRI").sum()
        }).dropna()
        w["10W_MA"] = w["Close"].rolling(10).mean()
        w["30W_MA"] = w["Close"].rolling(30).mean()
        w["40W_MA"] = w["Close"].rolling(40).mean()
        w["RSI14"] = rsi(w["Close"],14)
        ema12=w["Close"].ewm(span=12, adjust=False).mean(); ema26=w["Close"].ewm(span=26, adjust=False).mean()
        w["MACD"] = ema12-ema26; w["MACD_signal"] = w["MACD"].ewm(span=9, adjust=False).mean(); w["MACD_hist"] = w["MACD"]-w["MACD_signal"]
        return w
    if timeframe == "Yearly":
        return df.tail(756).copy()
    return df

# ----------------------
# V8.1 signal engine
# ----------------------
def get_bb_reference(df, idx, min_days, max_days, current_window):
    """BB pattern reference uses a 50-100 day chart pattern window by default.
    It does NOT compare only adjacent candles.
    """
    if idx < max_days:
        return None
    prev_zone = df.iloc[idx-max_days:idx-min_days]
    cur_zone = df.iloc[max(0, idx-current_window+1):idx+1]
    if prev_zone.empty or cur_zone.empty:
        return None
    return {
        "prev_low": float(prev_zone["Low"].min()),
        "prev_high": float(prev_zone["High"].max()),
        "cur_low": float(cur_zone["Low"].min()),
        "cur_high": float(cur_zone["High"].max()),
        "prev_low_date": prev_zone["Low"].idxmin(),
        "prev_high_date": prev_zone["High"].idxmax(),
    }

def add_signal(rows, ticker, name, colour, detail, score, date=""):
    direction = "買入觀察" if colour=="green" else "賣出/做空觀察" if colour=="red" else "注意"
    rows.append({"Date":date, "Ticker":ticker, "Signal":name, "Direction":direction, "Details":detail, "Score":score, "Colour":colour})

def signals_for_index(ticker, df, idx, bench_df=None, cfg=None):
    cfg = cfg or RULES_CONFIG
    rows=[]
    if idx <= 0 or idx >= len(df):
        return rows
    t=df.iloc[idx]; p=df.iloc[idx-1]
    date=df.index[idx].date().isoformat()
    gap=(t["Open"]-p["Close"])/p["Close"]*100 if p["Close"] else 0
    vm=t["Volume"]/t["Volume20"] if not pd.isna(t.get("Volume20",np.nan)) and t["Volume20"] else np.nan
    gap_pct=float(cfg.get("gap_threshold_pct",1.0))
    volume_mult=float(cfg.get("high_volume_mult",1.5))
    super_mult=float(cfg.get("super_high_volume_mult",2.5))

    if t["Open"]>p["High"] and gap>=gap_pct:
        if not pd.isna(vm) and vm>=super_mult:
            add_signal(rows,ticker,"SUPER HIGH VOLUME GAP UP 超高量跳空高開","green",f"Open {t['Open']:.2f} > previous high {p['High']:.2f}; gap {gap:.2f}%; volume {vm:.2f}x Avg20",rule_score("Super_High_Volume_Gap_Up",35),date)
        elif not pd.isna(vm) and vm>=volume_mult:
            add_signal(rows,ticker,"HIGH VOLUME GAP UP 高量跳空高開","green",f"Open {t['Open']:.2f} > previous high {p['High']:.2f}; gap {gap:.2f}%; volume {vm:.2f}x Avg20",rule_score("High_Volume_Gap_Up",25),date)
        else:
            add_signal(rows,ticker,"GAP UP 高開突破","green",f"Open {t['Open']:.2f} > previous high {p['High']:.2f}; gap {gap:.2f}%",rule_score("Gap_Up",15),date)

    if t["Open"]<p["Low"] and gap<=-gap_pct:
        if not pd.isna(vm) and vm>=volume_mult:
            add_signal(rows,ticker,"GAP DOWN 高量跌破","red",f"Open {t['Open']:.2f} < previous low {p['Low']:.2f}; gap {gap:.2f}%; volume {vm:.2f}x Avg20",rule_score("High_Volume_Gap_Down",-25),date)
        else:
            add_signal(rows,ticker,"GAP DOWN 低開跌破","red",f"Open {t['Open']:.2f} < previous low {p['Low']:.2f}; gap {gap:.2f}%",rule_score("Gap_Down",-15),date)

    # New V8.1 BB: compare current 5-day low/high against chart-pattern support/resistance from 50-100 days ago.
    tol=float(cfg.get("bb_tolerance_pct",3.0))/100
    min_days=int(cfg.get("bb_min_lookback_days",50))
    max_days=int(cfg.get("bb_max_lookback_days",100))
    cur_win=int(cfg.get("bb_current_window_days",5))
    ref=get_bb_reference(df, idx, min_days, max_days, cur_win)
    if ref:
        low_diff=(ref["cur_low"]-ref["prev_low"])/ref["prev_low"] if ref["prev_low"] else np.nan
        high_diff=(ref["cur_high"]-ref["prev_high"])/ref["prev_high"] if ref["prev_high"] else np.nan
        if not pd.isna(low_diff) and abs(low_diff)<=tol:
            add_signal(rows,ticker,"BB反彈 / BB Buy - 前低形態支撐","green",f"Current {cur_win}D low {ref['cur_low']:.2f} is near previous {min_days}-{max_days}D pattern low {ref['prev_low']:.2f}; diff {low_diff*100:.2f}%",rule_score("BB_Buy",20),date)
        if not pd.isna(high_diff) and abs(high_diff)<=tol:
            add_signal(rows,ticker,"BB反跌 / BB Sell - 前高形態阻力","red",f"Current {cur_win}D high {ref['cur_high']:.2f} is near previous {min_days}-{max_days}D pattern high {ref['prev_high']:.2f}; diff {high_diff*100:.2f}%",rule_score("BB_Sell",-20),date)

    # Divergence approximation based on rolling lows/highs, not adjacent candles.
    if idx>=60:
        prev = df.iloc[idx-60:idx-20]
        cur = df.iloc[idx-10:idx+1]
        prev_low_i = prev["Low"].idxmin(); cur_low_i = cur["Low"].idxmin()
        prev_high_i = prev["High"].idxmax(); cur_high_i = cur["High"].idxmax()
        if df.loc[cur_low_i,"Low"] < df.loc[prev_low_i,"Low"] and df.loc[cur_low_i,"RSI14"] > df.loc[prev_low_i,"RSI14"]:
            add_signal(rows,ticker,"RSI低檔背離","green",f"Price lower low, RSI higher over pattern window",rule_score("RSI_Divergence",16),date)
        if df.loc[cur_low_i,"Low"] < df.loc[prev_low_i,"Low"] and df.loc[cur_low_i,"MACD"] > df.loc[prev_low_i,"MACD"]:
            add_signal(rows,ticker,"MACD低檔背離","green",f"Price lower low, MACD higher over pattern window",rule_score("MACD_Divergence",16),date)
        if df.loc[cur_high_i,"High"] > df.loc[prev_high_i,"High"] and df.loc[cur_high_i,"RSI14"] < df.loc[prev_high_i,"RSI14"]:
            add_signal(rows,ticker,"RSI高檔背離","red",f"Price higher high, RSI lower over pattern window",-abs(rule_score("RSI_Divergence",16)),date)
        if df.loc[cur_high_i,"High"] > df.loc[prev_high_i,"High"] and df.loc[cur_high_i,"MACD"] < df.loc[prev_high_i,"MACD"]:
            add_signal(rows,ticker,"MACD高檔背離","red",f"Price higher high, MACD lower over pattern window",-abs(rule_score("MACD_Divergence",16)),date)

    if idx>=12:
        recent=df.iloc[idx-11:idx]
        down_vol=recent[recent["Close"]<recent["Open"]]["Volume"]
        max_down=down_vol.max() if len(down_vol) else recent["Volume"].max()
        if t["Close"]>t["Open"] and t["Volume"]>max_down and t["Close"]>t.get("MA10", -np.inf):
            add_signal(rows,ticker,"Pocket Pivot 買點","green",f"Up volume > recent down volume; close above MA10",rule_score("Pocket_Pivot",22),date)
    if idx>=25 and not any(pd.isna([t["MA5"],t["MA10"],t["MA20"]])):
        width=(max(t["MA5"],t["MA10"],t["MA20"])-min(t["MA5"],t["MA10"],t["MA20"]))/t["Close"]*100
        if width<=2 and t["MA5"]>t["MA10"]>t["MA20"] and t["Close"]>t["MA5"]:
            add_signal(rows,ticker,"老王 5/10/20 糾結向上","green",f"MA cluster width {width:.2f}%",rule_score("MA_5_10_20_UP",12),date)
        if width<=2 and t["MA5"]<t["MA10"]<t["MA20"] and t["Close"]<t["MA5"]:
            add_signal(rows,ticker,"老王 5/10/20 糾結向下","red",f"MA cluster width {width:.2f}%",rule_score("MA_5_10_20_DOWN",-12),date)
    if bench_df is not None and not bench_df.empty and idx>21 and len(bench_df)>21:
        try:
            sret=df["Close"].iloc[idx]/df["Close"].iloc[idx-21]-1
            bret=bench_df["Close"].iloc[-1]/bench_df["Close"].iloc[-21]-1
            diff=(sret-bret)*100
            if diff>3: add_signal(rows,ticker,"強于大盤","green",f"20D relative return +{diff:.2f} pp",rule_score("Relative_Strength",8),date)
            if diff<-3: add_signal(rows,ticker,"弱于大盤","red",f"20D relative return {diff:.2f} pp",rule_score("Relative_Weakness",-8),date)
        except Exception:
            pass
    if not pd.isna(t.get("MACD",np.nan)):
        if t["MACD"]>0:
            add_signal(rows,ticker,"MACD零軸以上","green",f"MACD {t['MACD']:.2f}",rule_score("MACD_Above_Zero",5),date)
        else:
            add_signal(rows,ticker,"MACD零軸以下","red",f"MACD {t['MACD']:.2f}",rule_score("MACD_Below_Zero",-5),date)
    return rows

def signals_for(ticker, df, bench_df=None):
    if df.empty:
        return []
    return signals_for_index(ticker, df, len(df)-1, bench_df, RULES_CONFIG)

def score_for_index(ticker, df, idx, bench_df=None):
    return int(sum(r["Score"] for r in signals_for_index(ticker, df, idx, bench_df, RULES_CONFIG)))

# ----------------------
# Chart builder
# ----------------------
def plot_stock(df, ticker, timeframe="Daily", chart_type="Candlestick", scale="Normal", height=720):
    d = df.dropna(subset=["Open","High","Low","Close"]).copy()
    if d.empty:
        return go.Figure()
    d = d.tail(180 if timeframe=="Daily" else 120 if timeframe=="Weekly" else 756)
    rows = 4
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[0.56,0.16,0.16,0.12], subplot_titles=(f"{ticker} {timeframe}", "Volume", "MACD", "RSI"))
    up = d["Close"] >= d["Open"]
    colors = np.where(up, "#00d77a", "#ff255b")
    if chart_type == "Candlestick":
        fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], increasing_line_color="#00d77a", increasing_fillcolor="#00d77a", decreasing_line_color="#ff255b", decreasing_fillcolor="#ff255b", name="Candlestick"), row=1, col=1)
    elif chart_type == "Bar":
        fig.add_trace(go.Ohlc(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], increasing_line_color="#00d77a", decreasing_line_color="#ff255b", name="OHLC Bar"), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=d.index, y=d["Close"], mode="lines", line=dict(color="#f6c72d", width=2), name="Close"), row=1, col=1)
    if timeframe == "Weekly":
        for col, colour in [("10W_MA","#f6c72d"),("30W_MA","#7ac9ff"),("40W_MA","#ffffff")]:
            if col in d:
                fig.add_trace(go.Scatter(x=d.index, y=d[col], mode="lines", line=dict(color=colour, width=1.6), name=col), row=1, col=1)
    else:
        for col, colour in [("MA5","#f6c72d"),("MA10","#00d77a"),("MA20","#7ac9ff"),("MA50","#ffffff"),("MA60","#9966ff"),("MA240","#ffb000")]:
            if col in d:
                fig.add_trace(go.Scatter(x=d.index, y=d[col], mode="lines", line=dict(color=colour, width=1.2), name=col), row=1, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=colors, name="Volume"), row=2, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["MACD_hist"], marker_color=np.where(d["MACD_hist"]>=0,"#00d77a","#ff255b"), name="MACD Hist"), row=3, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], line=dict(color="#7ac9ff", width=1.3), name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD_signal"], line=dict(color="#f6c72d", width=1.3), name="Signal"), row=3, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI14"], line=dict(color="#f6c72d", width=1.5), name="RSI14"), row=4, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ff255b", row=4, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00d77a", row=4, col=1)
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=10,r=10,t=35,b=20), hovermode="x unified", showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(5,8,15,0.9)", xaxis_rangeslider_visible=False)
    fig.update_yaxes(autorange=True, fixedrange=False, row=1, col=1)
    fig.update_yaxes(type="log" if scale == "Log" else "linear", row=1, col=1)
    fig.update_yaxes(autorange=True, fixedrange=False, row=2, col=1)
    fig.update_yaxes(autorange=True, fixedrange=False, row=3, col=1)
    fig.update_yaxes(range=[0,100], row=4, col=1)
    return fig

# ----------------------
# Backtesting
# ----------------------
def backtest_entries(df, rule, threshold=60, direction="Long"):
    d = df.copy()
    if rule == "Gap Up":
        entry = d["Open"] > d["High"].shift(1)
    elif rule == "High Volume Gap Up":
        entry = (d["Open"] > d["High"].shift(1)) & (d["Volume"] > d["Volume20"] * float(RULES_CONFIG.get("high_volume_mult",1.5)))
    elif rule == "Super High Volume Gap Up":
        entry = (d["Open"] > d["High"].shift(1)) & (d["Volume"] > d["Volume20"] * float(RULES_CONFIG.get("super_high_volume_mult",2.5)))
    elif rule == "Score >= threshold":
        scores = pd.Series([score_for_index("BT", d, i) if i>100 else 0 for i in range(len(d))], index=d.index)
        entry = scores >= threshold
    elif rule == "Score <= threshold":
        scores = pd.Series([score_for_index("BT", d, i) if i>100 else 0 for i in range(len(d))], index=d.index)
        entry = scores <= threshold
    elif rule == "BB Buy":
        entry = pd.Series([any(r["Signal"].startswith("BB反彈") for r in signals_for_index("BT", d, i)) if i>100 else False for i in range(len(d))], index=d.index)
    elif rule == "BB Sell":
        entry = pd.Series([any(r["Signal"].startswith("BB反跌") for r in signals_for_index("BT", d, i)) if i>100 else False for i in range(len(d))], index=d.index)
    elif rule == "MACD cross up":
        entry = (d["MACD"] > 0) & (d["MACD"].shift(1) <= 0)
    elif rule == "MACD cross down":
        entry = (d["MACD"] < 0) & (d["MACD"].shift(1) >= 0)
    else:
        entry = pd.Series(False, index=d.index)
    return entry.fillna(False)

def run_backtest(df, rule, direction="Long", hold_days=10, initial_capital=10000.0, risk_per_trade_pct=100.0, threshold=60):
    d = df.copy().dropna(subset=["Open", "High", "Low", "Close"])
    entries = backtest_entries(d, rule, threshold, direction)
    trades = []
    equity = initial_capital
    equity_points = []
    for idx in list(d.index[entries]):
        loc = d.index.get_loc(idx)
        exit_loc = loc + int(hold_days)
        if exit_loc >= len(d):
            continue
        entry_price = float(d.iloc[loc]["Close"])
        exit_price = float(d.iloc[exit_loc]["Close"])
        if entry_price <= 0:
            continue
        ret = (entry_price - exit_price) / entry_price if direction == "Short" else (exit_price - entry_price) / entry_price
        deployed = equity * (risk_per_trade_pct / 100.0)
        pnl = deployed * ret
        equity += pnl
        signal_score = score_for_index("BT", d, loc)
        trades.append({
            "Entry Date": idx.date().isoformat(),
            "Exit Date": d.index[exit_loc].date().isoformat(),
            "Rule": rule,
            "Score": signal_score,
            "Direction": direction,
            "Entry": round(entry_price, 2),
            "Exit": round(exit_price, 2),
            "Holding Days": int(hold_days),
            "Return %": round(ret * 100, 2),
            "P/L $": round(pnl, 2),
            "Equity": round(equity, 2),
        })
        equity_points.append({"Date": d.index[exit_loc], "Equity": equity})
    trades_df = pd.DataFrame(trades)
    eq_df = pd.DataFrame(equity_points)
    if trades_df.empty:
        stats = {"Total Trades": 0, "Win Rate %": 0, "Average Return %": 0, "Profit Factor": 0, "Max Drawdown %": 0, "Final Equity": round(initial_capital,2)}
        return trades_df, eq_df, stats, entries
    wins = trades_df[trades_df["Return %"] > 0]
    losses = trades_df[trades_df["Return %"] <= 0]
    gross_profit = wins["P/L $"].sum() if not wins.empty else 0
    gross_loss = abs(losses["P/L $"].sum()) if not losses.empty else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf') if gross_profit > 0 else 0
    equity_curve = trades_df["Equity"]
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max * 100
    stats = {
        "Total Trades": int(len(trades_df)),
        "Win Rate %": round((trades_df["Return %"] > 0).mean() * 100, 2),
        "Average Return %": round(trades_df["Return %"].mean(), 2),
        "Median Return %": round(trades_df["Return %"].median(), 2),
        "Largest Win %": round(trades_df["Return %"].max(), 2),
        "Largest Loss %": round(trades_df["Return %"].min(), 2),
        "Profit Factor": round(profit_factor, 2) if np.isfinite(profit_factor) else "∞",
        "Max Drawdown %": round(drawdown.min(), 2),
        "Final Equity": round(float(trades_df["Equity"].iloc[-1]), 2),
    }
    return trades_df, eq_df, stats, entries

def plot_backtest_chart(df, ticker, entries, scale="Normal", height=650):
    d = df.dropna(subset=["Open","High","Low","Close"]).copy().tail(756)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], increasing_line_color="#00d77a", increasing_fillcolor="#00d77a", decreasing_line_color="#ff255b", decreasing_fillcolor="#ff255b", name="Price"))
    for col, colour in [("MA20","#7ac9ff"),("MA50","#ffffff"),("MA240","#f6c72d")]:
        if col in d:
            fig.add_trace(go.Scatter(x=d.index, y=d[col], mode="lines", line=dict(color=colour, width=1.2), name=col))
    eidx = [i for i in entries.index[entries] if i in d.index]
    if eidx:
        fig.add_trace(go.Scatter(x=eidx, y=d.loc[eidx, "Low"]*0.98, mode="markers", marker=dict(symbol="triangle-up", size=11, color="#00d77a"), name="Entry"))
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=10,r=10,t=35,b=25), title=f"{ticker} Backtest Entries", xaxis_rangeslider_visible=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(5,8,15,0.9)")
    fig.update_yaxes(autorange=True, type="log" if scale == "Log" else "linear")
    return fig

# ----------------------
# Sidebar controls
# ----------------------
with st.sidebar:
    st.session_state.lang = st.radio("Language / 語言", ["中文", "English"], index=0 if st.session_state.lang=="中文" else 1, horizontal=True)
    lang = st.session_state.lang
    page_options = ["Cover", "Scanner", "Chart", "Market", "Backtesting", "Position Size", "Portfolio", "Journal"]
    labels = {"Cover":"封面 Cover", "Scanner":"交易系統 Scanner", "Chart":"圖表 Chart", "Market":"大盤 Market", "Backtesting":"回測 Backtesting", "Position Size":"倉位 Position", "Portfolio":"組合 Portfolio", "Journal":"日誌 Journal"}
    selected_label = st.radio("Page", [labels[p] for p in page_options], index=page_options.index(st.session_state.page) if st.session_state.page in page_options else 0)
    st.session_state.page = [p for p in page_options if labels[p]==selected_label][0]
    st.markdown("---")
    default_tickers = "TSLA, RKLB, ASTS, PLTR, NVDA, SOFI"
    tickers_raw = st.text_area("Counters / 股票代號", value=default_tickers)
    benchmark = st.selectbox("Benchmark / 大盤", ["QQQ","SPY","DIA","IWM"], index=0)
    timeframe = st.selectbox("Timeframe / 週期", ["Daily", "Weekly", "Yearly"], index=0)
    interval = st.selectbox("Price interval / 更新間隔", ["1d","15m","5m","1m"], index=0)
    period_options = ["3mo","6mo","1y","2y","5y"] if interval=="1d" else ["5d","1mo","3mo","6mo"]
    period = st.selectbox("Data period", period_options, index=2 if interval=="1d" else 1)
    chart_type = st.selectbox("Chart type / 圖表", ["Candlestick", "Line", "Bar"], index=0)
    chart_scale = st.radio("Scale / 坐標", ["Normal", "Log"], index=0, horizontal=True)
    chart_height = st.slider("Chart height / 圖高度", 520, 950, 700, 20)
    auto_refresh = st.checkbox("Auto-refresh live quotes", value=False)
    refresh_seconds = st.number_input("Refresh seconds", min_value=30, max_value=3600, value=60, step=30)
    st.markdown("---")
    gap_pct = st.number_input("Gap threshold (%)", min_value=0.1, max_value=20.0, value=float(RULES_CONFIG.get("gap_threshold_pct",1.0)), step=0.1)
    volume_mult = st.number_input("High volume threshold", min_value=1.0, max_value=10.0, value=float(RULES_CONFIG.get("high_volume_mult",1.5)), step=0.1)
    bb_tolerance = st.number_input("BB near tolerance (%) / BB接近容許值", min_value=0.5, max_value=10.0, value=float(RULES_CONFIG.get("bb_tolerance_pct",3.0)), step=0.5)
    bb_min = st.number_input("BB pattern min days", min_value=20, max_value=150, value=int(RULES_CONFIG.get("bb_min_lookback_days",50)), step=5)
    bb_max = st.number_input("BB pattern max days", min_value=30, max_value=250, value=int(RULES_CONFIG.get("bb_max_lookback_days",100)), step=5)
    st.caption("V8.1: BB compares current pattern to previous chart-pattern high/low, e.g. 50-100 days.")

if auto_refresh and st_autorefresh is not None:
    st_autorefresh(interval=int(refresh_seconds)*1000, key="tsla23t_v81_refresh")

# UI settings update config for current run
RULES_CONFIG["gap_threshold_pct"] = gap_pct
RULES_CONFIG["high_volume_mult"] = volume_mult
RULES_CONFIG["bb_tolerance_pct"] = bb_tolerance
RULES_CONFIG["bb_min_lookback_days"] = int(bb_min)
RULES_CONFIG["bb_max_lookback_days"] = int(bb_max)

tickers=[t.strip().upper() for t in tickers_raw.replace("\n",",").split(",") if t.strip()]
lang = st.session_state.lang

# ----------------------
# Pages
# ----------------------
if st.session_state.page == "Cover":
    st.markdown(f"<h1 style='color:#f6c72d;'>TSLA23T Trading Rule System {APP_VERSION}</h1>", unsafe_allow_html=True)
    st.caption(DISCLAIMER_ZH if lang=="中文" else DISCLAIMER_EN)
    st.markdown("""
<div class='rulebox'>
<h3>V8.1 Rules Given / 規則</h3>
<ol>
<li>Show share price change in dollars and percentage: e.g. +$2.35, +1.25%.</li>
<li>Scanner first page shows only price, change, RSI, MACD, score and signal tags. MA values are hidden from the card.</li>
<li>Charts are not shown on the first scanner page. Use the View Chart button to open the chart page.</li>
<li>Backtesting can test the net score: Score >= threshold for buy and Score <= threshold for sell/short.</li>
<li>Date period includes 3 months.</li>
<li>Cover page shows only rules, not feature badges.</li>
<li>BB uses previous chart-pattern high/low over a selected lookback range, e.g. 50 to 100 days, instead of adjacent single candles.</li>
</ol>
</div>
""", unsafe_allow_html=True)
    if st.button("进入系统 / Enter System", type="primary", use_container_width=True):
        st.session_state.page = "Scanner"
        st.rerun()

elif st.session_state.page == "Scanner":
    st.markdown(f"<h1 style='color:#f6c72d;'>TSLA23T {APP_VERSION} Scanner</h1>", unsafe_allow_html=True)
    st.caption(DISCLAIMER_ZH if lang=="中文" else DISCLAIMER_EN)
    if st.button("Run Scanner / 開始掃描", type="primary"):
        bench_df = download_data(benchmark, period=period, interval=interval)
        results=[]; all_rows=[]
        for ticker in tickers:
            df = download_data(ticker, period=period, interval=interval)
            if df.empty or len(df)<2:
                st.error(f"No data found for {ticker}")
                continue
            rows = signals_for(ticker, df, bench_df)
            all_rows.extend(rows)
            r=df.iloc[-1]; prev=df.iloc[-2]
            price=float(r["Close"]); prev_price=float(prev["Close"])
            chg=price-prev_price; pct=chg/prev_price*100 if prev_price else 0
            score=int(sum(x["Score"] for x in rows)) if rows else 0
            results.append({"Ticker":ticker,"Price":price,"Change $":chg,"Change %":pct,"RSI":float(r.get("RSI14",np.nan)),"MACD":float(r.get("MACD",np.nan)),"Score":score,"Signals":rows,"Data":df})
        st.session_state.scanner_results = results
        st.session_state.alerts_df = pd.DataFrame(all_rows) if all_rows else pd.DataFrame()

    results = st.session_state.scanner_results
    if results:
        for item in sorted(results, key=lambda x:x["Score"], reverse=True):
            color = "green" if item["Change $"]>=0 else "red"
            sign = "+" if item["Change $"]>=0 else ""
            st.markdown(f"""
<div class='main-card'>
<div class='stock-title'>{item['Ticker']}</div>
<div class='price-big'>${item['Price']:.2f}</div>
<div class='{color}'>{sign}${item['Change $']:.2f} ({sign}{item['Change %']:.2f}%) &nbsp; | &nbsp; Score: {item['Score']}</div>
<div class='small-note'>RSI: {item['RSI']:.1f} &nbsp; | &nbsp; MACD: {item['MACD']:.2f}</div>
</div>
""", unsafe_allow_html=True)
            rows=item["Signals"]
            if rows:
                st.write(" ".join([f"`{r['Signal']} ({r['Score']:+d})`" for r in rows]))
            else:
                st.write("`No major signal / 暫無主要訊號`")
            if st.button(f"View Chart / 查看圖表 - {item['Ticker']}", key=f"chart_{item['Ticker']}"):
                st.session_state.selected_ticker = item["Ticker"]
                st.session_state.page = "Chart"
                st.rerun()
        if "alerts_df" in st.session_state and not st.session_state.alerts_df.empty:
            with st.expander("Detailed Alert Table / 詳細訊號表"):
                st.dataframe(st.session_state.alerts_df.drop(columns=["Colour"], errors="ignore"), use_container_width=True)
                st.download_button("Download Alerts CSV", st.session_state.alerts_df.drop(columns=["Colour"], errors="ignore").to_csv(index=False).encode("utf-8-sig"), "TSLA23T_V8_1_alerts.csv", "text/csv")
    else:
        st.info("Press Run Scanner. Chart is hidden from scanner first page. Use View Chart after scanning.")

elif st.session_state.page == "Chart":
    st.header(f"Chart / 圖表: {st.session_state.selected_ticker}")
    ticker = st.selectbox("Select ticker", tickers if tickers else [st.session_state.selected_ticker], index=0 if st.session_state.selected_ticker not in tickers else tickers.index(st.session_state.selected_ticker))
    st.session_state.selected_ticker = ticker
    df = download_data(ticker, period=period, interval=interval)
    if df.empty:
        st.error(f"No data found for {ticker}")
    else:
        cdf = make_chart_timeframe(df, timeframe)
        st.plotly_chart(plot_stock(cdf, ticker, timeframe, chart_type, chart_scale, chart_height), use_container_width=True, config={"displaylogo":False, "scrollZoom":True})
        if st.button("Back to Scanner / 返回掃描器"):
            st.session_state.page = "Scanner"
            st.rerun()

elif st.session_state.page == "Market":
    st.header("Market Dashboard")
    cols=st.columns(4)
    for i,m in enumerate(["SPY","QQQ","IWM","DIA"]):
        df=download_data(m, period="2y", interval="1d")
        if df.empty:
            cols[i].error(m); continue
        r=df.iloc[-1]; prev=df.iloc[-2]
        chg=float(r["Close"]-prev["Close"]); pct=chg/prev["Close"]*100 if prev["Close"] else 0
        trend="Up" if r["Close"]>r["MA240"] and r["MA60"]>df["MA60"].iloc[-10] else "Down/Weak"
        cols[i].metric(m, f"{r['Close']:.2f}", f"{chg:+.2f} ({pct:+.2f}%) | RSI {r['RSI14']:.1f} | {trend}")

elif st.session_state.page == "Backtesting":
    st.markdown(f"<h1 style='color:#f6c72d;'>TSLA23T {APP_VERSION} Backtesting</h1>", unsafe_allow_html=True)
    st.caption("Suggested score thresholds: Buy when Score >= 60; Sell/Short or avoid when Score <= -30. You can adjust and test.")
    c1, c2, c3 = st.columns(3)
    with c1:
        bt_ticker = st.text_input("Ticker / 股票代號", value="TSLA").upper()
        bt_period = st.selectbox("Backtest period", ["3mo", "6mo", "1y", "2y", "5y", "10y", "max"], index=4)
        bt_timeframe = st.selectbox("Backtest timeframe", ["Daily", "Weekly"], index=0)
    with c2:
        bt_rule = st.selectbox("Rule / 規則", ["Score >= threshold", "Score <= threshold", "Gap Up", "High Volume Gap Up", "Super High Volume Gap Up", "BB Buy", "BB Sell", "MACD cross up", "MACD cross down"], index=0)
        bt_direction = st.selectbox("Direction", ["Long", "Short"], index=0)
        default_threshold = int(RULES_CONFIG.get("buy_score_threshold",60)) if " >= " in bt_rule else int(RULES_CONFIG.get("sell_score_threshold",-30))
        score_threshold = st.number_input("Score threshold", min_value=-150, max_value=150, value=default_threshold, step=5)
    with c3:
        hold_days = st.number_input("Holding days", min_value=1, max_value=260, value=10, step=1)
        initial_capital = st.number_input("Initial capital", min_value=100.0, value=10000.0, step=500.0)
        deploy_pct = st.number_input("Capital used per trade (%)", min_value=1.0, max_value=100.0, value=100.0, step=5.0)
    if st.button("Run Backtest / 開始回測", type="primary"):
        bt_df = download_data(bt_ticker, period=bt_period, interval="1d")
        if bt_df.empty:
            st.error(f"No data found for {bt_ticker}")
        else:
            if bt_timeframe == "Weekly":
                bt_df = make_chart_timeframe(bt_df, "Weekly")
                if "10W_MA" in bt_df: bt_df["MA20"] = bt_df["10W_MA"]
                if "30W_MA" in bt_df: bt_df["MA50"] = bt_df["30W_MA"]
                if "40W_MA" in bt_df: bt_df["MA240"] = bt_df["40W_MA"]
            trades_df, eq_df, stats, entries = run_backtest(bt_df, bt_rule, bt_direction, hold_days, initial_capital, deploy_pct, score_threshold)
            st.subheader("Performance Summary")
            mcols = st.columns(5)
            mcols[0].metric("Trades", stats.get("Total Trades",0))
            mcols[1].metric("Win Rate", f"{stats.get('Win Rate %',0)}%")
            mcols[2].metric("Avg Return", f"{stats.get('Average Return %',0)}%")
            mcols[3].metric("Max DD", f"{stats.get('Max Drawdown %',0)}%")
            mcols[4].metric("Final Equity", f"${stats.get('Final Equity',initial_capital):,.2f}")
            st.json(stats)
            st.plotly_chart(plot_backtest_chart(bt_df, bt_ticker, entries, chart_scale, 650), use_container_width=True, config={"displaylogo":False, "scrollZoom":True})
            if not eq_df.empty:
                st.subheader("Equity Curve")
                st.line_chart(eq_df.set_index("Date")["Equity"])
            st.subheader("Trade List")
            if trades_df.empty:
                st.info("No historical trades found for this rule and period.")
            else:
                st.dataframe(trades_df, use_container_width=True)
                st.download_button("Download Backtest CSV", trades_df.to_csv(index=False).encode("utf-8-sig"), f"TSLA23T_{bt_ticker}_{bt_rule}_backtest.csv", "text/csv")
            st.warning("Backtest is simplified: it excludes slippage, commission, tax, liquidity limits and intraday execution differences. Educational use only.")

elif st.session_state.page == "Position Size":
    st.header("Position Size Calculator")
    capital=st.number_input("Account capital", min_value=0.0, value=10000.0, step=100.0)
    risk_pct=st.number_input("Risk per trade (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    entry=st.number_input("Entry price", min_value=0.0, value=100.0, step=0.1)
    stop=st.number_input("Stop-loss price", min_value=0.0, value=95.0, step=0.1)
    risk_amount=capital*risk_pct/100; per_share=abs(entry-stop); shares=math.floor(risk_amount/per_share) if per_share>0 else 0
    st.metric("Risk amount", f"${risk_amount:,.2f}"); st.metric("Suggested shares", f"{shares}"); st.metric("Approx position value", f"${shares*entry:,.2f}")

elif st.session_state.page == "Portfolio":
    st.header("Portfolio Dashboard")
    holdings=st.text_area("Ticker,Shares,AverageCost", value="TSLA,10,250\nRKLB,100,8\nASTS,50,20")
    out=[]
    for line in holdings.splitlines():
        parts=[p.strip() for p in line.split(',')]
        if len(parts)!=3: continue
        try:
            t,sh,cost=parts[0].upper(),float(parts[1]),float(parts[2])
            df=download_data(t, period="5d", interval="1d")
            if df.empty: continue
            price=float(df.iloc[-1]["Close"]); out.append({"Ticker":t,"Shares":sh,"Avg Cost":cost,"Last Price":round(price,2),"Market Value":round(price*sh,2),"P/L $":round((price-cost)*sh,2),"P/L %":round((price/cost-1)*100,2) if cost else 0})
        except Exception:
            pass
    if out:
        st.dataframe(pd.DataFrame(out), use_container_width=True)
    else:
        st.info("Enter holdings above.")

else:
    st.header("Trading Journal")
    st.write("Downloadable CSV journal template.")
    template=pd.DataFrame(columns=["Date","Ticker","Setup","Direction","Entry","Stop","Exit","Result","Notes"])
    st.download_button("Download Journal Template CSV", template.to_csv(index=False).encode("utf-8-sig"), "TSLA23T_journal_template.csv", "text/csv")
