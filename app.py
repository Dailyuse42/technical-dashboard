"""
לוח ניתוח טכני -- אינדיקטורים טכניים אובייקטיביים המחושבים מנתוני מחיר
היסטוריים, עבור כל טיקר. כל מספר בעמוד הזה הוא חישוב סטנדרטי וגלוי.
אין כאן החלטת קנייה/מכירה/החזקה, יעד מחיר, או ייעוץ השקעות שנוצר על
ידי הכלי -- ראה את ההבהרה בתחתית העמוד ואת README.md להסבר למה זו
גבול מכוון.

קונצנזוס האנליסטים המוצג בעמוד זה (אם קיים) הוא נתון צד-שלישי המדווח
על ידי Yahoo Finance -- דעתם של אנליסטים אמיתיים בוול סטריט, מיוחסת
להם באופן מפורש, ולא נוצר או מומלץ על ידי לוח המחוונים הזה.
"""

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data
import indicators as ind

st.set_page_config(page_title="לוח ניתוח טכני", layout="wide", page_icon="📊")

st.markdown(
    """
    <style>
    html, body, [class*="css"] { direction: rtl; text-align: right; }
    [data-testid="stAppViewContainer"] { direction: rtl; }
    [data-testid="stMetric"] { direction: rtl; text-align: right; }
    [data-testid="stMetricLabel"] { justify-content: flex-end; }
    [data-testid="stMetricValue"] { text-align: right; }
    .stTextInput input { direction: ltr; text-align: left; }
    div[data-testid="stHorizontalBlock"] { direction: rtl; }

    /* Streamlit's own styles set text-align:left on markdown/caption
       paragraphs regardless of page direction -- override explicitly. */
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stText"],
    [data-testid="stAlertContentInfo"],
    [data-testid="stAlertContentError"],
    [data-testid="stHeading"],
    [data-testid="stHeading"] h1,
    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3,
    [data-testid="stHeadingWithActionElements"] {
        text-align: right !important;
    }
    [data-testid="stMarkdownContainer"] ul,
    [data-testid="stMarkdownContainer"] ol {
        padding-right: 1.5em;
        padding-left: 0;
    }

    /* st.dataframe renders to <canvas> and ignores CSS entirely -- those
       tables are rendered via st.table (plain HTML) instead, which these
       rules do control. */
    [data-testid="stTable"] table { direction: rtl; }
    [data-testid="stTable"] th, [data-testid="stTable"] td { text-align: right !important; }
    thead tr th { text-align: right !important; }

    /* Wide tables (6+ columns) don't fit a phone screen -- scroll them
       horizontally inside their own container instead of letting Streamlit
       clip the overflow (which silently hides columns with no way to
       reach them on touch). */
    [data-testid="stTable"] {
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
        max-width: 100%;
    }
    [data-testid="stTable"] table { white-space: nowrap; }

    @media (max-width: 640px) {
        .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.4rem; }
        h1 { font-size: 1.5rem !important; }
        [data-testid="stHeading"] h3 { font-size: 1.15rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Colored horizontal-bar visualizations. Streamlit's built-in st.progress
# only supports one theme color, so these are hand-built HTML/CSS -- the
# bar fills left-to-right regardless of RTL context (same convention as
# the chart time axes: magnitude bars read left-to-right universally).
# ---------------------------------------------------------------------------

def bar_row_html(label: str, value: float, max_value: float, color: str, value_label: str | None = None, subtitle: str | None = None, min_value: float = 0) -> str:
    span = max_value - min_value
    pct = 0 if span <= 0 else max(0, min(100, (value - min_value) / span * 100))
    val_disp = value_label if value_label is not None else f"{value:.0f}"
    sub = f'<div style="font-size:0.78rem; color:#8b949e; margin-top:3px;">{subtitle}</div>' if subtitle else ""
    return f"""<div style="margin-bottom:18px;">
  <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; row-gap:2px; margin-bottom:6px;">
    <span style="font-size:0.95rem; color:#e6edf3;">{label}</span>
    <span style="font-size:1.05rem; font-weight:700; color:{color};">{val_disp}</span>
  </div>
  <div style="direction:ltr; background:#1c2330; border-radius:8px; height:10px; overflow:hidden;">
    <div style="width:{pct:.1f}%; height:100%; background:{color}; border-radius:8px;"></div>
  </div>
  {sub}
</div>"""


def bars_container(rows_html: list[str]) -> str:
    return '<div style="background:#161b22; border-radius:10px; padding:18px 20px 4px;">' + "".join(rows_html) + "</div>"


def score_color(v: float) -> str:
    if v >= 70:
        return "#22c55e"
    if v >= 40:
        return "#f59e0b"
    return "#ef4444"


def rsi_color(v: float) -> str:
    if v >= 70 or v <= 30:
        return "#f59e0b"
    return "#38bdf8"


def adx_color(v: float) -> str:
    if v >= 25:
        return "#22c55e"
    if v >= 20:
        return "#f59e0b"
    return "#6b7280"


NEUTRAL_BLUE = "#38bdf8"
NEUTRAL_GRAY = "#6b7280"


def margin_color(v: float) -> str:
    if v >= 0.20:
        return "#22c55e"
    if v >= 0.10:
        return "#f59e0b"
    return "#ef4444"


def growth_color(v: float) -> str:
    if v >= 0.15:
        return "#22c55e"
    if v >= 0.0:
        return "#f59e0b"
    return "#ef4444"


def leverage_color(v: float) -> str:
    if v <= 2:
        return "#22c55e"
    if v <= 4:
        return "#f59e0b"
    return "#ef4444"


def payout_color(v: float) -> str:
    if v <= 0.6:
        return "#22c55e"
    if v <= 0.9:
        return "#f59e0b"
    return "#ef4444"


def streak_color(years: int) -> str:
    if years == 0:
        return NEUTRAL_GRAY
    if years >= 10:
        return "#22c55e"
    if years >= 3:
        return "#f59e0b"
    return "#ef4444"


def rec_color(rec_key: str) -> str:
    if rec_key in ("strong_buy", "buy"):
        return "#22c55e"
    if rec_key == "hold":
        return "#f59e0b"
    if rec_key in ("sell", "strong_sell"):
        return "#ef4444"
    return NEUTRAL_GRAY


def atr_pct_color(v: float) -> str:
    if v <= 0.02:
        return NEUTRAL_BLUE
    if v <= 0.04:
        return "#f59e0b"
    return "#ef4444"


def fund_bar(label: str, value: float | None, max_value: float, color_fn_or_color, is_pct: bool = False, suffix: str = "", subtitle: str | None = None, decimals: int = 1) -> str:
    """
    A bar row for a fundamentals metric. `value` is in natural units (e.g.
    0.276 for 27.6%, not 27.6) when is_pct=True. Negative values are shown
    in the numeric label but clamped to zero bar width -- valuation
    multiples are colored a single neutral blue (magnitude only, no
    good/bad judgment); profitability/growth/leverage/payout use
    color_fn to reflect standard, disclosed thresholds.
    """
    if value is None:
        return bar_row_html(label, 0, 1, NEUTRAL_GRAY, value_label="—")
    color = color_fn_or_color(value) if callable(color_fn_or_color) else color_fn_or_color
    disp = value * 100 if is_pct else value
    bar_max = max_value * 100 if is_pct else max_value
    bar_value = max(0.0, disp)
    return bar_row_html(label, bar_value, bar_max, color, value_label=f"{disp:,.{decimals}f}{suffix}", subtitle=subtitle)


def volume_gauge_html(ratio: float) -> str:
    clamped = max(0.0, min(2.0, ratio))
    pct = clamped / 2.0 * 100
    if ratio < 0.7:
        color, label = "#f59e0b", "מחזור נמוך — חוסר עניין"
    elif ratio > 1.3:
        color, label = "#22c55e", "מחזור גבוה — עניין מוגבר"
    else:
        color, label = "#38bdf8", "מחזור בטווח רגיל"
    return f"""<div>
  <div style="direction:ltr; position:relative; background:#1c2330; border-radius:8px; height:10px; margin-top:8px;">
    <div style="position:absolute; top:0; left:0; width:{pct:.1f}%; height:100%; background:{color}; border-radius:8px;"></div>
  </div>
  <div style="direction:ltr; display:flex; justify-content:space-between; font-size:0.75rem; color:#8b949e; margin-top:6px;">
    <span>0x</span><span>ממוצע (1x)</span><span>2x+</span>
  </div>
  <div style="color:{color}; font-weight:700; margin-top:6px;">{ratio:.2f}x — {label}</div>
</div>"""


st.title("📊 לוח ניתוח טכני")
st.caption(
    "אינדיקטורים טכניים אובייקטיביים המחושבים מנתוני מחיר היסטוריים. "
    "תיאורי בלבד — לא המלצה. ראה הבהרה בתחתית העמוד."
)

col1, col2 = st.columns([3, 1])
with col1:
    ticker_input = st.text_input("טיקר", value="", placeholder="לדוגמה: AAPL, MSFT, LLY").strip().upper()
with col2:
    st.write("")
    st.write("")
    search = st.button("חפש", type="primary", width="stretch")

if not ticker_input:
    st.info("הזן טיקר למעלה ולחץ על חפש.")
    st.stop()

if not search and "last_ticker" not in st.session_state:
    st.stop()

if search:
    st.session_state["last_ticker"] = ticker_input

ticker = st.session_state.get("last_ticker", ticker_input)

with st.spinner(f"טוען {ticker}..."):
    try:
        snapshot = data.get_snapshot(ticker)
    except ValueError:
        st.error(f"לא נמצאו נתונים עבור הטיקר '{ticker}'.")
        st.stop()

    df = data.get_ohlcv(ticker, period="2y")
    if df.empty or len(df) < 60:
        st.error(f"אין מספיק היסטוריית מחירים עבור '{ticker}'.")
        st.stop()

    analyst = data.get_analyst_consensus(ticker)
    fundamentals = data.get_fundamentals(ticker)
    dividend_streak = data.get_dividend_growth_streak(ticker)
    earnings_history = data.get_earnings_surprise_history(ticker)
    quarterly_revenue = data.get_quarterly_revenue(ticker)
    ownership = data.get_ownership_snapshot(ticker)
    insider_tx = data.get_insider_transactions(ticker)
    institutional_holders = data.get_institutional_holders(ticker)

close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]

# ---------------------------------------------------------------------------
# חישובי האינדיקטורים
# ---------------------------------------------------------------------------

sma50 = ind.sma(close, 50)
sma200 = ind.sma(close, 200)
ema20, ema50, ema100, ema200 = ind.ema(close, 20), ind.ema(close, 50), ind.ema(close, 100), ind.ema(close, 200)
rsi_series = ind.rsi(close, 14)
macd_line, signal_line, hist = ind.macd(close)
atr_series = ind.atr(high, low, close, 14)
adx_series, plus_di, minus_di = ind.adx(high, low, close, 14)
obv_series = ind.obv(close, volume)
vol_ratio = ind.volume_ratio(volume, 20)

swing_highs, swing_lows = ind.find_swings(high, low, lookback=10)
daily_structure_raw = ind.structure_label(swing_highs, swing_lows)
STRUCTURE_HE = {
    "Uptrend": "מבנה עולה: פסגות עולות ושפלים עולים (HH + HL)",
    "Downtrend": "מבנה יורד: פסגות יורדות ושפלים יורדים (LH + LL)",
    "Mixed": "מבנה מעורב: אין רצף עקבי של HH/HL או LH/LL",
    "Not enough": "לא נמצאו מספיק נקודות שיא/שפל לקביעת מבנה",
}
if daily_structure_raw.startswith("Uptrend"):
    daily_structure = STRUCTURE_HE["Uptrend"]
elif daily_structure_raw.startswith("Downtrend"):
    daily_structure = STRUCTURE_HE["Downtrend"]
elif daily_structure_raw.startswith("Mixed"):
    daily_structure = STRUCTURE_HE["Mixed"]
else:
    daily_structure = STRUCTURE_HE["Not enough"]

weekly = df.resample("W").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
weekly_wma10 = ind.wma(weekly["Close"], 10)
weekly_wma30 = ind.wma(weekly["Close"], 30)
if len(weekly) > 30 and weekly["Close"].iloc[-1] > weekly_wma10.iloc[-1] > weekly_wma30.iloc[-1]:
    weekly_trend = "מגמה שבועית עולה (מחיר מעל WMA10/WMA30 עולים)"
    weekly_trend_en = "Uptrend"
elif len(weekly) > 30 and weekly["Close"].iloc[-1] < weekly_wma10.iloc[-1] < weekly_wma30.iloc[-1]:
    weekly_trend = "מגמה שבועית יורדת"
    weekly_trend_en = "Downtrend"
else:
    weekly_trend = "מגמה שבועית מעורבת"
    weekly_trend_en = "Mixed"

price = float(close.iloc[-1])
last_date = close.index[-1].date()

options_summary = data.get_options_summary(ticker, price)

ema_values = {
    "EMA 20": float(ema20.iloc[-1]), "EMA 50": float(ema50.iloc[-1]),
    "EMA 100": float(ema100.iloc[-1]), "EMA 200": float(ema200.iloc[-1]),
}

score = ind.technical_condition_score(
    price=price,
    ma50=float(sma50.iloc[-1]) if not pd.isna(sma50.iloc[-1]) else None,
    ma200=float(sma200.iloc[-1]) if not pd.isna(sma200.iloc[-1]) else None,
    ema_values=ema_values,
    daily_structure=daily_structure_raw,
    weekly_structure=weekly_trend_en,
    rsi_val=float(rsi_series.iloc[-1]) if not pd.isna(rsi_series.iloc[-1]) else None,
    macd_hist_last=float(hist.iloc[-1]) if not pd.isna(hist.iloc[-1]) else None,
    macd_hist_prev=float(hist.iloc[-2]) if len(hist) > 1 and not pd.isna(hist.iloc[-2]) else None,
    volume_ratio_val=vol_ratio,
    obv_series=obv_series,
)

# ---------------------------------------------------------------------------
# כותרת
# ---------------------------------------------------------------------------

hdr1, hdr2, hdr3 = st.columns([2, 1, 1])
with hdr1:
    name = snapshot.get("name") or ticker
    st.subheader(f"{ticker} — {name}")
    sector = snapshot.get("sector")
    industry = snapshot.get("industry")
    if sector:
        st.caption(f"{sector}" + (f" · {industry}" if industry else ""))
with hdr2:
    st.metric("מחיר סגירה אחרון", f"\\${price:,.2f}", help=f"נכון ל-{last_date}")
with hdr3:
    earnings = snapshot.get("next_earnings_date")
    if earnings:
        try:
            days_out = (pd.Timestamp(earnings).date() - datetime.now().date()).days
            if days_out >= 0:
                st.metric("דוח רבעוני הבא", f"בעוד {days_out} ימים", help=str(earnings))
            else:
                st.metric("דוח רבעוני הבא", "תאריך לא מאומת")
        except Exception:
            st.metric("דוח רבעוני הבא", str(earnings))
    else:
        st.metric("דוח רבעוני הבא", "לא זמין")

st.divider()

# ---------------------------------------------------------------------------
# ציון מצב טכני
# ---------------------------------------------------------------------------

st.subheader("ציון מצב טכני")
st.caption(
    "סיכום 0-100 של המצב הנוכחי לפי יישור מגמה, מומנטום והשתתפות נפח. "
    "זהו תיאור של המצב הטכני הנוכחי ביחס למדדים טכניים מקובלים — "
    "זו אינה דירוג איכות וזו אינה המלצה."
)
total_score = score["total"]
trend_score = score["components"].get("Trend alignment", 0)
momentum_score = score["components"].get("Momentum", 0)
volume_score = score["components"].get("Volume participation", 0)

score_rows = [
    bar_row_html("ציון כללי", total_score, 100, score_color(total_score), value_label=f"{total_score:.0f} / 100"),
    bar_row_html("יישור מגמה", trend_score, 100, score_color(trend_score), value_label=f"{trend_score:.0f} / 100"),
    bar_row_html("מומנטום", momentum_score, 100, score_color(momentum_score), value_label=f"{momentum_score:.0f} / 100"),
    bar_row_html("השתתפות נפח", volume_score, 100, score_color(volume_score), value_label=f"{volume_score:.0f} / 100"),
]
st.markdown(bars_container(score_rows), unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------------------
# קונצנזוס אנליסטים (וול סטריט) -- נתון צד-שלישי מיוחס
# ---------------------------------------------------------------------------

st.subheader("קונצנזוס אנליסטים (וול סטריט)")
st.caption(
    "דעת אנליסטים בוול סטריט כפי שמדווחת ומצטברת על ידי Yahoo Finance — "
    "נתון צד-שלישי המיוחס לאנליסטים עצמם, ולא המלצה של לוח המחוונים הזה."
)
REC_HE = {
    "strong_buy": "קנייה חזקה", "buy": "קנייה", "hold": "החזקה",
    "sell": "מכירה", "strong_sell": "מכירה חזקה", "none": "אין נתונים",
}
if analyst.get("number_of_analysts"):
    rec_key = (analyst.get("recommendation_key") or "none").lower()
    rec_c = rec_color(rec_key)
    n_analysts = analyst.get("number_of_analysts")
    tmp = analyst.get("target_mean_price")
    thp, tlp = analyst.get("target_high_price"), analyst.get("target_low_price")

    rows = [bar_row_html("קונצנזוס", 100, 100, rec_c, value_label=REC_HE.get(rec_key, rec_key), subtitle=f"ציון ממוצע (1=קנייה חזקה, 5=מכירה חזקה): {analyst.get('recommendation_mean')}")]
    rows.append(bar_row_html("מספר אנליסטים", n_analysts, 40, NEUTRAL_BLUE, value_label=str(n_analysts)))
    if tmp:
        upside = (tmp / price - 1) * 100
        upside_color = "#22c55e" if upside >= 0 else "#ef4444"
        rows.append(bar_row_html(
            "יעד מחיר ממוצע", min(100, max(0, upside + 50)), 100, upside_color,
            value_label=f"${tmp:,.2f}", subtitle=f"{upside:+.1f}% ביחס למחיר הנוכחי",
        ))
    if thp and tlp:
        pos_in_range = (price - tlp) / (thp - tlp) * 100 if thp != tlp else 50
        rows.append(bar_row_html(
            "מיקום המחיר בטווח היעדים", min(100, max(0, pos_in_range)), 100, NEUTRAL_BLUE,
            value_label=f"${tlp:,.0f} – ${thp:,.0f}", subtitle="מיקום המחיר הנוכחי בין נמוך היעדים לגבוה שבהם",
        ))
    st.markdown(bars_container(rows), unsafe_allow_html=True)
else:
    st.caption("אין נתוני קונצנזוס אנליסטים זמינים עבור טיקר זה.")

st.divider()

# ---------------------------------------------------------------------------
# יסודות והערכת שווי
# ---------------------------------------------------------------------------

st.subheader("יסודות והערכת שווי")
st.caption("יחסי הערכת שווי ורווחיות סטנדרטיים, כפי שמדווחים על ידי Yahoo Finance.")


def _pct(v):
    return f"{v * 100:.1f}%" if v is not None else "—"


def _ratio(v):
    return f"{v:.1f}" if v is not None else "—"


div_rate = fundamentals.get("dividend_rate")
fc1, fc2, fc3 = st.columns(3)

with fc1:
    st.markdown("**מכפילי הערכת שווי**")
    st.caption("צבע אחיד (כחול) — עוצמה/גובה המכפיל בלבד, ללא שיפוט זול/יקר.")
    valuation_rows = [
        fund_bar("P/E (רווח עבר)", fundamentals.get("trailing_pe"), 60, NEUTRAL_BLUE),
        fund_bar("P/E (רווח צפוי)", fundamentals.get("forward_pe"), 60, NEUTRAL_BLUE),
        fund_bar("PEG", fundamentals.get("peg_ratio"), 4, NEUTRAL_BLUE),
        fund_bar("מחיר/מכירות", fundamentals.get("price_to_sales"), 20, NEUTRAL_BLUE),
        fund_bar("מחיר/הון עצמי", fundamentals.get("price_to_book"), 45, NEUTRAL_BLUE),
        fund_bar("EV/EBITDA", fundamentals.get("ev_to_ebitda"), 40, NEUTRAL_BLUE),
    ]
    st.markdown(bars_container(valuation_rows), unsafe_allow_html=True)

with fc2:
    st.markdown("**רווחיות וצמיחה**")
    st.caption("ירוק/צהוב/אדום לפי ספים סטנדרטיים (למשל שולי רווח מעל 20% = ירוק).")
    profitability_rows = [
        fund_bar("שולי רווח נקי", fundamentals.get("profit_margin"), 0.5, margin_color, is_pct=True, suffix="%"),
        fund_bar("שולי רווח תפעולי", fundamentals.get("operating_margin"), 0.5, margin_color, is_pct=True, suffix="%"),
        fund_bar("צמיחת הכנסות (שנתי)", fundamentals.get("revenue_growth"), 0.4, growth_color, is_pct=True, suffix="%"),
        fund_bar("צמיחת רווחים (שנתי)", fundamentals.get("earnings_growth"), 0.4, growth_color, is_pct=True, suffix="%"),
    ]
    st.markdown(bars_container(profitability_rows), unsafe_allow_html=True)

with fc3:
    st.markdown("**מינוף ודיבידנד**")
    st.caption("חוב/EBITDA ויחס חלוקה לפי ספי מינוף/קיימות מקובלים.")
    leverage_rows = [
        fund_bar("חוב/EBITDA", fundamentals.get("debt_to_ebitda"), 8, leverage_color),
        fund_bar("תשואת דיבידנד", fundamentals.get("dividend_yield"), 0.08, NEUTRAL_BLUE, is_pct=True, suffix="%", subtitle=(f"${div_rate:.2f} לשנה" if div_rate else None)),
        fund_bar("יחס חלוקה", fundamentals.get("payout_ratio"), 1.5, payout_color, is_pct=True, suffix="%"),
        fund_bar("רצף העלאות דיבידנד", dividend_streak, 25, streak_color, suffix=" שנים", decimals=0),
    ]
    st.markdown(bars_container(leverage_rows), unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------------------
# גרף מחיר: נרות + MA50/MA200, נפח מסחר
# ---------------------------------------------------------------------------

st.subheader("גרף מחיר")
chart_df = df.tail(252)
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03
)
fig.add_trace(
    go.Candlestick(
        x=chart_df.index, open=chart_df["Open"], high=chart_df["High"],
        low=chart_df["Low"], close=chart_df["Close"], name="מחיר",
        increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
    ),
    row=1, col=1,
)
fig.add_trace(go.Scatter(x=chart_df.index, y=sma50.reindex(chart_df.index), name="MA50", line=dict(width=1.3, color="#38bdf8")), row=1, col=1)
fig.add_trace(go.Scatter(x=chart_df.index, y=sma200.reindex(chart_df.index), name="MA200", line=dict(width=1.3, color="#f59e0b")), row=1, col=1)
vol_colors = ["#22c55e" if c >= o else "#ef4444" for o, c in zip(chart_df["Open"], chart_df["Close"])]
fig.add_trace(go.Bar(x=chart_df.index, y=chart_df["Volume"], name="נפח", marker_color=vol_colors), row=2, col=1)
fig.update_layout(
    height=550, xaxis_rangeslider_visible=False, margin=dict(t=20, b=20),
    legend=dict(orientation="h"), template="plotly_dark",
    paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
)
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# RSI / MACD / ADX
# ---------------------------------------------------------------------------

p1, p2, p3 = st.columns(3)

with p1:
    st.markdown("**RSI (14)**")
    rsi_last = float(rsi_series.iloc[-1]) if not pd.isna(rsi_series.iloc[-1]) else None
    if rsi_last is not None:
        label = "קניית יתר (מעל 70)" if rsi_last > 70 else "מכירת יתר (מתחת ל-30)" if rsi_last < 30 else "ניטרלי"
        st.markdown(
            bars_container([bar_row_html("RSI נוכחי", rsi_last, 100, rsi_color(rsi_last), value_label=f"{rsi_last:.1f}", subtitle=label)]),
            unsafe_allow_html=True,
        )
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=chart_df.index, y=rsi_series.reindex(chart_df.index), line=dict(width=1.3, color="#38bdf8")))
    fig_rsi.add_hline(y=70, line_dash="dot", line_color="gray")
    fig_rsi.add_hline(y=30, line_dash="dot", line_color="gray")
    fig_rsi.update_layout(height=220, margin=dict(t=10, b=10), yaxis_range=[0, 100], template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
    st.plotly_chart(fig_rsi, width="stretch")

with p2:
    st.markdown("**MACD (12, 26, 9)**")
    hist_last = float(hist.iloc[-1]) if not pd.isna(hist.iloc[-1]) else None
    if hist_last is not None:
        st.metric("היסטוגרמה", f"{hist_last:.2f}", help="חיובי = MACD מעל קו האיתות")
    fig_macd = go.Figure()
    fig_macd.add_trace(go.Scatter(x=chart_df.index, y=macd_line.reindex(chart_df.index), name="MACD", line=dict(width=1.3, color="#38bdf8")))
    fig_macd.add_trace(go.Scatter(x=chart_df.index, y=signal_line.reindex(chart_df.index), name="איתות", line=dict(width=1.3, color="#f59e0b")))
    hist_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in hist.reindex(chart_df.index).fillna(0)]
    fig_macd.add_trace(go.Bar(x=chart_df.index, y=hist.reindex(chart_df.index), name="היסטוגרמה", marker_color=hist_colors))
    fig_macd.update_layout(height=220, margin=dict(t=10, b=10), legend=dict(orientation="h"), template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
    st.plotly_chart(fig_macd, width="stretch")

with p3:
    st.markdown("**ADX (14) / +DI / -DI**")
    adx_last = float(adx_series.iloc[-1]) if not pd.isna(adx_series.iloc[-1]) else None
    if adx_last is not None:
        strength = "מגמה חזקה (מעל 25)" if adx_last > 25 else "מגמה חלשה / מתהווה (מתחת ל-25)"
        st.markdown(
            bars_container([bar_row_html("ADX", adx_last, 50, adx_color(adx_last), value_label=f"{adx_last:.1f}", subtitle=strength)]),
            unsafe_allow_html=True,
        )
    fig_adx = go.Figure()
    fig_adx.add_trace(go.Scatter(x=chart_df.index, y=adx_series.reindex(chart_df.index), name="ADX", line=dict(width=1.5, color="#a78bfa")))
    fig_adx.add_trace(go.Scatter(x=chart_df.index, y=plus_di.reindex(chart_df.index), name="+DI", line=dict(width=1, color="#22c55e")))
    fig_adx.add_trace(go.Scatter(x=chart_df.index, y=minus_di.reindex(chart_df.index), name="-DI", line=dict(width=1, color="#ef4444")))
    fig_adx.add_hline(y=25, line_dash="dot", line_color="gray")
    fig_adx.update_layout(height=220, margin=dict(t=10, b=10), legend=dict(orientation="h"), template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
    st.plotly_chart(fig_adx, width="stretch")

st.divider()

# ---------------------------------------------------------------------------
# מבנה, סידור ממוצעים, מגמה שבועית
# ---------------------------------------------------------------------------

s1, s2, s3 = st.columns(3)

with s1:
    st.markdown("**מבנה מחיר**")
    st.write(daily_structure)
    st.caption(f"זוהו {len(swing_highs)} נקודות שיא ו-{len(swing_lows)} נקודות שפל (lookback=10)")

with s2:
    st.markdown("**סידור ממוצעים (EMA)**")
    ema_df = pd.DataFrame(
        {"ממוצע": list(ema_values.keys()), "ערך": [f"${v:,.2f}" for v in ema_values.values()]}
    )
    st.table(ema_df.style.hide(axis="index"))
    stacked_up = ema_values["EMA 20"] > ema_values["EMA 50"] > ema_values["EMA 100"] > ema_values["EMA 200"]
    stacked_down = ema_values["EMA 20"] < ema_values["EMA 50"] < ema_values["EMA 100"] < ema_values["EMA 200"]
    st.caption("סידור עולה (20>50>100>200)" if stacked_up else "סידור יורד (20<50<100<200)" if stacked_down else "סידור מעורב / לא מלא")

with s3:
    st.markdown("**מגמה שבועית**")
    st.write(weekly_trend)
    if len(weekly) > 30:
        st.caption(f"WMA10: \\${weekly_wma10.iloc[-1]:,.2f} · WMA30: \\${weekly_wma30.iloc[-1]:,.2f}")

st.divider()

# ---------------------------------------------------------------------------
# נפח מסחר, תנודתיות
# ---------------------------------------------------------------------------

v1, v2 = st.columns(2)

with v1:
    st.markdown("**נפח מסחר מול ממוצע 20 יום**")
    if vol_ratio is not None:
        st.markdown(volume_gauge_html(vol_ratio), unsafe_allow_html=True)
    obv_recent = obv_series.dropna()
    if len(obv_recent) >= 21:
        obv_dir = "עולה" if obv_recent.iloc[-1] > obv_recent.iloc[-21] else "יורד"
        st.caption(f"OBV (נפח מצטבר): {obv_dir} ב-20 המפגשים האחרונים")

with v2:
    st.markdown("**תנודתיות (ATR-14)**")
    atr_last = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else None
    if atr_last is not None:
        atr_pct = atr_last / price
        st.markdown(
            bars_container([bar_row_html(
                "ATR (% מהמחיר)", atr_pct * 100, 8, atr_pct_color(atr_pct),
                value_label=f"{atr_pct * 100:.1f}%", subtitle="טווח אמיתי ממוצע ב-14 המפגשים האחרונים, כאחוז מהמחיר הנוכחי",
            )]),
            unsafe_allow_html=True,
        )
        st.caption(f"1.0x ATR = \\${atr_last:,.2f} · 1.5x ATR = \\${atr_last * 1.5:,.2f} · 2.0x ATR = \\${atr_last * 2:,.2f}")

st.divider()

# ---------------------------------------------------------------------------
# כוח יחסי מול סקטור ומדד S&P 500
# ---------------------------------------------------------------------------

st.subheader("כוח יחסי")
sector_etf = data.sector_etf_for(snapshot.get("sector"))
benchmark_tickers = tuple(t for t in [sector_etf, data.BENCHMARK_TICKER] if t)
benchmarks_raw = data.get_benchmark_closes(benchmark_tickers, period="2y")
benchmarks = {}
if sector_etf and sector_etf in benchmarks_raw:
    benchmarks[f"סקטור ({sector_etf})"] = benchmarks_raw[sector_etf]
if data.BENCHMARK_TICKER in benchmarks_raw:
    benchmarks["S&P 500 (SPY)"] = benchmarks_raw[data.BENCHMARK_TICKER]

if benchmarks:
    rs_table = ind.relative_strength_table(close, benchmarks)
    rs_table.index = ["חודש" if i == "1 month" else "3 חודשים" if i == "3 months" else "6 חודשים" for i in rs_table.index]
    rs_table.columns = ["מניה" if c == "Stock" else c for c in rs_table.columns]
    display_table = rs_table.copy()
    for col in display_table.columns:
        display_table[col] = display_table[col].apply(lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "—")
    st.table(display_table)
    st.caption("תשואה בכל טווח זמן נגרר. עמודות 'vs' הן תשואת המניה פחות תשואת המדד.")
else:
    st.caption("נתוני מדד השוואה אינם זמינים.")

st.divider()

# ---------------------------------------------------------------------------
# היסטוריית דוחות רבעוניים
# ---------------------------------------------------------------------------

st.subheader("היסטוריית דוחות רבעוניים")
st.caption("תחזית אנליסטים מול EPS בפועל בדוחות האחרונים, ומגמת הכנסות רבעונית. היסטוריה בלבד — לא תחזית.")

eh1, eh2 = st.columns(2)
with eh1:
    st.markdown("**הפתעות רווח (EPS)**")
    if not earnings_history.empty:
        eh_display = earnings_history.copy()
        eh_display.index = eh_display.index.tz_localize(None).date
        eh_display = eh_display.rename(columns={
            "EPS Estimate": "תחזית EPS", "Reported EPS": "EPS בפועל", "Surprise(%)": "הפתעה %",
        })
        for col in ["תחזית EPS", "EPS בפועל"]:
            eh_display[col] = eh_display[col].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
        eh_display["הפתעה %"] = eh_display["הפתעה %"].apply(lambda v: f"{v:+.1f}%" if pd.notna(v) else "—")
        beats = (earnings_history["Surprise(%)"] > 0).sum()
        st.caption(f"{beats} מתוך {len(earnings_history)} הדוחות האחרונים עברו את התחזית")
        st.table(eh_display)
    else:
        st.caption("נתוני היסטוריית דוחות אינם זמינים.")

with eh2:
    st.markdown("**מגמת הכנסות רבעונית**")
    if not quarterly_revenue.empty:
        fig_rev = go.Figure()
        fig_rev.add_trace(go.Bar(
            x=[d.strftime("%Y-%m") for d in quarterly_revenue.index],
            y=quarterly_revenue.values,
            marker_color="#38bdf8",
        ))
        fig_rev.update_layout(height=260, margin=dict(t=10, b=10), template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
        st.plotly_chart(fig_rev, width="stretch")
        if len(quarterly_revenue) >= 5:
            latest, year_ago = quarterly_revenue.iloc[-1], quarterly_revenue.iloc[-5]
            yoy = (latest / year_ago - 1) * 100 if year_ago else None
            if yoy is not None:
                st.caption(f"הכנסות הרבעון האחרון לעומת אותו רבעון אשתקד: {yoy:+.1f}%")
    else:
        st.caption("נתוני הכנסות רבעוניים אינם זמינים.")

st.divider()

# ---------------------------------------------------------------------------
# בעלות ותשואת שורט
# ---------------------------------------------------------------------------

st.subheader("בעלות ותשואת שורט")
st.caption(
    "נתוני בעלות ופוזיציות שורט כפי שמדווחים על ידי Yahoo Finance — עסקאות פנים "
    "מדווחות בהתאם לחובת גילוי (Form 4), ולא נבחרות או מודגשות על ידי לוח המחוונים הזה."
)

o1, o2, o3, o4 = st.columns(4)
o1.metric("מוחזק ע\"י בעלי עניין", _pct(ownership.get("held_by_insiders")))
o2.metric("מוחזק ע\"י מוסדיים", _pct(ownership.get("held_by_institutions")))
o3.metric("שורט % מהפלואט", _pct(ownership.get("short_percent_of_float")))
o4.metric("ימי כיסוי (Short Ratio)", _ratio(ownership.get("short_ratio")))

own1, own2 = st.columns(2)
with own1:
    st.markdown("**עסקאות פנים אחרונות**")
    if not insider_tx.empty:
        it_display = insider_tx.rename(columns={
            "Start Date": "תאריך", "Insider": "שם", "Position": "תפקיד",
            "Transaction": "פרטי עסקה", "Shares": "מניות", "Value": "שווי",
        }).copy()
        if "מניות" in it_display.columns:
            it_display["מניות"] = it_display["מניות"].apply(lambda v: f"{v:,.0f}" if pd.notna(v) else "—")
        if "שווי" in it_display.columns:
            it_display["שווי"] = it_display["שווי"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "—")
        st.table(it_display)
    else:
        st.caption("אין נתוני עסקאות פנים זמינים.")

with own2:
    st.markdown("**מחזיקים מוסדיים גדולים**")
    if not institutional_holders.empty:
        ih_display = institutional_holders.rename(columns={
            "Holder": "מחזיק", "pctHeld": "% מהחברה", "Shares": "מניות", "pctChange": "שינוי",
        }).copy()
        if "% מהחברה" in ih_display.columns:
            ih_display["% מהחברה"] = ih_display["% מהחברה"].apply(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—")
        if "מניות" in ih_display.columns:
            ih_display["מניות"] = ih_display["מניות"].apply(lambda v: f"{v:,.0f}" if pd.notna(v) else "—")
        if "שינוי" in ih_display.columns:
            ih_display["שינוי"] = ih_display["שינוי"].apply(lambda v: f"{v * 100:+.2f}%" if pd.notna(v) else "—")
        st.table(ih_display)
    else:
        st.caption("אין נתוני מחזיקים מוסדיים זמינים.")

st.divider()

# ---------------------------------------------------------------------------
# קריאת שוק האופציות
# ---------------------------------------------------------------------------

st.subheader("קריאת שוק האופציות")
st.caption(
    "תנודתיות גלומה ויחס Put/Call בפקיעה הקרובה ביותר — משקף את מה שהשוק מתמחר "
    "כרגע מבחינת אי-ודאות וכיוון, ואינו המלצה למסחר באופציות."
)
if options_summary:
    op1, op2, op3, op4 = st.columns(4)
    iv = options_summary.get("atm_implied_volatility")
    op1.metric("תנודתיות גלומה (ATM)", _pct(iv))
    pcr = options_summary.get("put_call_volume_ratio")
    op2.metric("יחס Put/Call (נפח)", _ratio(pcr))
    op3.metric("עניין פתוח בקולים", f"{options_summary.get('call_open_interest', 0):,}")
    op4.metric("עניין פתוח בפוטים", f"{options_summary.get('put_open_interest', 0):,}")
    st.caption(f"פקיעה: {options_summary.get('expiration')}")
else:
    st.caption("אין נתוני אופציות זמינים עבור טיקר זה.")

st.divider()

# ---------------------------------------------------------------------------
# תמיכה והתנגדות
# ---------------------------------------------------------------------------

st.subheader("רמות תמיכה והתנגדות")
ma_levels = {
    "MA50": float(sma50.iloc[-1]) if not pd.isna(sma50.iloc[-1]) else None,
    "MA200": float(sma200.iloc[-1]) if not pd.isna(sma200.iloc[-1]) else None,
}
support, resistance = ind.nearby_levels(price, swing_highs, swing_lows, ma_levels)
LEVEL_LABEL_HE = {"Prior swing high": "שיא קודם", "Prior swing low": "שפל קודם", "MA50": "ממוצע נע 50", "MA200": "ממוצע נע 200"}

sr1, sr2 = st.columns(2)
with sr1:
    st.markdown("**תמיכה (מתחת למחיר הנוכחי)**")
    if support:
        support_df = pd.DataFrame(
            [{"רמה": LEVEL_LABEL_HE.get(s["label"], s["label"]), "מחיר": f"${s['price']:,.2f}", "מרחק": f"{s['distance_pct']:.1f}%"} for s in support]
        )
        st.table(support_df.style.hide(axis="index"))
    else:
        st.caption("לא נמצאו רמות בקרבת מקום.")
with sr2:
    st.markdown("**התנגדות (מעל המחיר הנוכחי)**")
    if resistance:
        resistance_df = pd.DataFrame(
            [{"רמה": LEVEL_LABEL_HE.get(r["label"], r["label"]), "מחיר": f"${r['price']:,.2f}", "מרחק": f"{r['distance_pct']:.1f}%"} for r in resistance]
        )
        st.table(resistance_df.style.hide(axis="index"))
    else:
        st.caption("לא נמצאו רמות בקרבת מקום.")

st.divider()

# ---------------------------------------------------------------------------
# מחשבון סיכון/סיכוי -- מונע על ידי המשתמש, אריתמטיקה בלבד
# ---------------------------------------------------------------------------

st.subheader("מחשבון סיכון/סיכוי")
st.caption(
    "הזן כניסה, סטופ ויעד משלך כדי לראות את היחס המתקבל. זו אריתמטיקה שאתה "
    "שולט בה — אין כאן רמה מוצעת או איתות לפתיחת פוזיציה."
)
rr1, rr2, rr3, rr4 = st.columns(4)
with rr1:
    rr_entry = st.number_input("כניסה", value=round(price, 2), step=0.01, format="%.2f")
with rr2:
    default_stop = round(price - (atr_last * 1.5 if atr_last else price * 0.03), 2)
    rr_stop = st.number_input("סטופ", value=default_stop, step=0.01, format="%.2f")
with rr3:
    default_target = round(price + (atr_last * 3 if atr_last else price * 0.06), 2)
    rr_target = st.number_input("יעד", value=default_target, step=0.01, format="%.2f")
with rr4:
    ratio = ind.risk_reward_ratio(rr_entry, rr_stop, rr_target)
    st.write("")
    st.write("")
    if ratio is not None:
        st.metric("יחס סיכון:סיכוי", f"1 : {ratio:.2f}")
    else:
        st.metric("יחס סיכון:סיכוי", "—", help="הכניסה והסטופ חייבים להיות שונים")

st.divider()

st.caption(
    "⚠️ לוח מחוונים זה מחשב אינדיקטורים טכניים סטנדרטיים מנתוני מחיר היסטוריים "
    "(דרך Yahoo Finance) ומודלים כמותיים בלבד. הוא אינו יוצר המלצות קנייה/מכירה/החזקה, "
    "יעדי מחיר, או ייעוץ בגודל פוזיציה. קונצנזוס האנליסטים המוצג למעלה, אם קיים, "
    "משקף דעות של אנליסטים אמיתיים בוול סטריט כפי שמדווחות על ידי Yahoo Finance — "
    "לא דעתו של לוח המחוונים. אין לראות בתוכן עמוד זה ייעוץ השקעות. "
    f"נתונים נכונים ל-{last_date}."
)
