"""
Standard technical-analysis indicators, computed from OHLCV price data.

Every function here returns a raw number, a disclosed ratio, or a
descriptive label of current conditions (e.g. "price above MA50") --
never a buy/sell/hold call, a price target, or a ranked recommendation.
That boundary is deliberate: this project shows what the indicators
say, not what to do about it.
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------------

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    return series.ewm(span=window, adjust=False).mean()


def wma(series: pd.Series, window: int) -> pd.Series:
    weights = np.arange(1, window + 1)
    return series.rolling(window).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------

def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Average True Range."""
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


# ---------------------------------------------------------------------------
# Trend strength: ADX / +DI / -DI
# ---------------------------------------------------------------------------

def adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14):
    """Wilder's ADX with +DI/-DI. Returns (adx, plus_di, minus_di)."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index
    )

    atr_val = atr(high, low, close, window)
    plus_di = 100 * (plus_dm.ewm(alpha=1 / window, adjust=False).mean() / atr_val)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / window, adjust=False).mean() / atr_val)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx_val = dx.ewm(alpha=1 / window, adjust=False).mean()
    return adx_val, plus_di, minus_di


# ---------------------------------------------------------------------------
# Volume
# ---------------------------------------------------------------------------

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


def volume_ratio(volume: pd.Series, window: int = 20) -> float | None:
    """Latest volume vs its trailing N-day average, as a multiple (e.g. 1.5 = 150%)."""
    if len(volume) < window + 1:
        return None
    avg = volume.iloc[-(window + 1):-1].mean()
    if not avg:
        return None
    return float(volume.iloc[-1] / avg)


# ---------------------------------------------------------------------------
# Price structure: swing highs/lows, HH/HL vs LH/LL
# ---------------------------------------------------------------------------

def find_swings(high: pd.Series, low: pd.Series, lookback: int = 10):
    """
    A swing high/low is a local extreme over a `lookback`-bar window on
    each side. Returns two lists of (index_label, price) tuples, oldest
    first.
    """
    swing_highs, swing_lows = [], []
    n = len(high)
    for i in range(lookback, n - lookback):
        window_high = high.iloc[i - lookback: i + lookback + 1]
        if high.iloc[i] == window_high.max():
            swing_highs.append((high.index[i], float(high.iloc[i])))
        window_low = low.iloc[i - lookback: i + lookback + 1]
        if low.iloc[i] == window_low.min():
            swing_lows.append((low.index[i], float(low.iloc[i])))
    return swing_highs, swing_lows


def structure_label(swing_highs: list, swing_lows: list) -> str:
    """Describes the last two swing highs and lows as HH/LH and HL/LL."""
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return "Not enough swing points to determine structure"

    higher_high = swing_highs[-1][1] > swing_highs[-2][1]
    higher_low = swing_lows[-1][1] > swing_lows[-2][1]
    lower_high = swing_highs[-1][1] < swing_highs[-2][1]
    lower_low = swing_lows[-1][1] < swing_lows[-2][1]

    if higher_high and higher_low:
        return "Uptrend structure: higher highs and higher lows (HH + HL)"
    if lower_high and lower_low:
        return "Downtrend structure: lower highs and lower lows (LH + LL)"
    return "Mixed structure: no consistent higher-high/higher-low or lower-high/lower-low pattern"


# ---------------------------------------------------------------------------
# Relative strength vs a benchmark
# ---------------------------------------------------------------------------

RS_WINDOWS = {"1 month": 21, "3 months": 63, "6 months": 126}


def period_return(close: pd.Series, days: int) -> float | None:
    if len(close) <= days:
        return None
    start = close.iloc[-(days + 1)]
    end = close.iloc[-1]
    if not start:
        return None
    return float(end / start - 1)


def relative_strength_table(stock_close: pd.Series, benchmarks: dict[str, pd.Series]) -> pd.DataFrame:
    """
    benchmarks: {label: close_series}, e.g. {"Sector (XLK)": ..., "S&P 500": ...}
    Returns a DataFrame indexed by window label, one column per series
    plus one "vs <benchmark>" column per benchmark.
    """
    rows = {}
    for window_label, days in RS_WINDOWS.items():
        row = {"Stock": period_return(stock_close, days)}
        for bench_label, bench_close in benchmarks.items():
            bench_ret = period_return(bench_close, days)
            row[bench_label] = bench_ret
            if row["Stock"] is not None and bench_ret is not None:
                row[f"vs {bench_label}"] = row["Stock"] - bench_ret
        rows[window_label] = row
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Support / resistance
# ---------------------------------------------------------------------------

def nearby_levels(current_price: float, swing_highs: list, swing_lows: list, ma_levels: dict, n: int = 5):
    """
    Collects swing highs/lows and moving-average values into a single
    sorted list of {label, price, side} near the current price. Purely
    descriptive -- these are prices where the stock previously reversed
    or where a widely-watched MA sits, not predictions.
    """
    candidates = []
    for label, price in ma_levels.items():
        if price is not None and not np.isnan(price):
            candidates.append({"label": label, "price": float(price)})
    for _, price in swing_highs[-10:]:
        candidates.append({"label": "Prior swing high", "price": price})
    for _, price in swing_lows[-10:]:
        candidates.append({"label": "Prior swing low", "price": price})

    for c in candidates:
        c["side"] = "resistance" if c["price"] > current_price else "support"
        c["distance_pct"] = (c["price"] / current_price - 1) * 100

    support = sorted(
        [c for c in candidates if c["side"] == "support"], key=lambda c: -c["price"]
    )[:n]
    resistance = sorted(
        [c for c in candidates if c["side"] == "resistance"], key=lambda c: c["price"]
    )[:n]
    return support, resistance


# ---------------------------------------------------------------------------
# Risk/reward calculator -- mechanical arithmetic only, no suggested levels
# ---------------------------------------------------------------------------

def risk_reward_ratio(entry: float, stop: float, target: float) -> float | None:
    risk = abs(entry - stop)
    reward = abs(target - entry)
    if risk == 0:
        return None
    return reward / risk


def target_for_ratio(entry: float, stop: float, ratio: float, direction: str = "long") -> float:
    risk = abs(entry - stop)
    if direction == "long":
        return entry + risk * ratio
    return entry - risk * ratio


# ---------------------------------------------------------------------------
# Technical condition score -- a descriptive summary, not a rating or signal.
# ---------------------------------------------------------------------------

def technical_condition_score(
    price: float,
    ma50: float | None,
    ma200: float | None,
    ema_values: dict,
    daily_structure: str,
    weekly_structure: str,
    rsi_val: float | None,
    macd_hist_last: float | None,
    macd_hist_prev: float | None,
    volume_ratio_val: float | None,
    obv_series: pd.Series,
) -> dict:
    """
    Returns {"total": float, "components": {label: score}} where every
    score is 0-100. Higher = more aligned with an established uptrend /
    more active participation -- a description of current conditions,
    not a quality rating or a signal to act on.
    """
    components = {}

    # Trend alignment: price vs MA50/MA200, EMA stack order, HH/HL structure, weekly agreement
    trend_bits = []
    if ma50 is not None:
        trend_bits.append(100.0 if price > ma50 else 0.0)
    if ma200 is not None:
        trend_bits.append(100.0 if price > ma200 else 0.0)
    ema20, ema50, ema100, ema200 = (
        ema_values.get("EMA 20"), ema_values.get("EMA 50"),
        ema_values.get("EMA 100"), ema_values.get("EMA 200"),
    )
    if all(v is not None for v in (ema20, ema50, ema100, ema200)):
        if ema20 > ema50 > ema100 > ema200:
            trend_bits.append(100.0)
        elif ema20 < ema50 < ema100 < ema200:
            trend_bits.append(0.0)
        else:
            trend_bits.append(50.0)
    if "Uptrend" in daily_structure:
        trend_bits.append(100.0)
    elif "Downtrend" in daily_structure:
        trend_bits.append(0.0)
    else:
        trend_bits.append(50.0)
    daily_up = "Uptrend" in daily_structure
    weekly_up = "Uptrend" in weekly_structure or "up" in weekly_structure.lower()
    daily_down = "Downtrend" in daily_structure
    weekly_down = "Downtrend" in weekly_structure or "down" in weekly_structure.lower()
    if (daily_up and weekly_up) or (daily_down and weekly_down):
        trend_bits.append(100.0)
    else:
        trend_bits.append(50.0)
    components["Trend alignment"] = float(np.mean(trend_bits)) if trend_bits else 50.0

    # Momentum: RSI level directly (0-100 already), MACD histogram direction
    momentum_bits = []
    if rsi_val is not None and not np.isnan(rsi_val):
        momentum_bits.append(float(rsi_val))
    if macd_hist_last is not None and macd_hist_prev is not None:
        if macd_hist_last > 0 and macd_hist_last > macd_hist_prev:
            momentum_bits.append(100.0)
        elif macd_hist_last > 0:
            momentum_bits.append(75.0)
        elif macd_hist_last < 0 and macd_hist_last < macd_hist_prev:
            momentum_bits.append(0.0)
        else:
            momentum_bits.append(25.0)
    components["Momentum"] = float(np.mean(momentum_bits)) if momentum_bits else 50.0

    # Volume participation: volume vs 20d average, OBV trend over the last 20 sessions
    volume_bits = []
    if volume_ratio_val is not None:
        volume_bits.append(float(min(volume_ratio_val, 2.0) / 2.0 * 100))
    if obv_series is not None and len(obv_series.dropna()) >= 21:
        recent_obv = obv_series.dropna().iloc[-21:]
        volume_bits.append(100.0 if recent_obv.iloc[-1] > recent_obv.iloc[0] else 0.0)
    components["Volume participation"] = float(np.mean(volume_bits)) if volume_bits else 50.0

    total = float(np.mean(list(components.values()))) if components else 50.0
    return {"total": total, "components": components}
