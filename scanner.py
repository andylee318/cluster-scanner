"""
Cluster Scanner — Botak, Engulfing, Wick, Volume, Volatility, 52W ATH,
Record Breakers + Unfilled Gap Ups
Scans KNOWN_STOCKS for today's bar matching several intraday patterns,
groups hits by industry (where applicable), and sends a Telegram alert if
any industry has enough same-day hits to count as a cluster (mirrors the
thresholds used in the Streamlit dashboard):
    - Engulfing:        > 1 ticker per industry  (>= 2)
    - Botak:            > 2 tickers per industry (>= 3)
    - Long Upper Wick:  > 2 tickers per industry  (>= 3)
    - Long Bottom Wick: > 2 tickers per industry  (>= 3)
    - Volume Cluster:   >= 3 tickers per industry (volume above 50D avg + up day)
    - 52W ATH:          >= 2 tickers per industry (closing price is a new 52-week high)
    - Unfilled Gap Up:  >= 2 tickers per industry (today's bar gapped up vs yesterday)

Also scans every ticker's own daily close-to-close % change history over
RECORD_LOOKBACK_PERIOD and flags any ticker where TODAY's % move is a new
all-time high (within that window) single-day % up-move or % down-move.

Also flags individual tickers (not clustered by industry) whose daily-range
Z-score (vs its own 20-day mean/stdev) is >= 2 today — a Volatility pickup
signal, same formula as the Streamlit dashboard's Volatility screen.

Also flags industry clusters of tickers whose TODAY's bar gapped up vs
YESTERDAY's bar. A bullish gap-up (today only) is:

    Yesterday's High:      100
                            ↑ GAP ↑
    Today's Low:           102

Since 102 > 100, there is a bullish gap between 100 and 102. This check
ONLY looks at today's latest bar vs. yesterday's bar — it does not walk
back through past history looking for older gaps that may still be open.
Because the gap is being detected on the same day it forms, it cannot
already be "filled" (that would require a future day's price action), so
there is no separate fill-check needed.

Also flags industry clusters where at least 2 tickers CLOSED at a new
52-week high (based on Close price, not the candle's intraday High). This
reuses the same 1y history already downloaded for the record-breaker check
(RECORD_LOOKBACK_PERIOD / record_dfs) — no extra download required.

Industries that appear in MORE THAN ONE cluster type (e.g. an industry that
clusters on both Engulfing and Volume the same day) are underlined in the
Telegram message to call out the overlap.

At the very top of the Telegram message, every ticker that appeared in
any of the sections below is listed once, in the order it was displayed,
separated by commas.

Intended to be run on a schedule (every 30 min during market hours) by
GitHub Actions. Safe to also run manually / locally for testing.

Robustness notes:
    - download_data() retries any ticker that failed in the parallel batch
      (e.g. yfinance's "database is locked" SQLite cache collision) one at
      a time, so a transient failure no longer silently drops a ticker.
    - send_telegram() splits long messages into <= 4000-char chunks on line
      boundaries (Telegram's hard limit is 4096) and prints Telegram's
      actual error body if a request is rejected.
"""

import os
import sys
import json
import time
import html
import datetime
from collections import Counter
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import numpy as np
import yfinance as yf

from config import INDUSTRIES, KNOWN_STOCKS
from telegram_card import send_telegram_image

# ------------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

STATE_FILE = "cluster_state.json"
MAX_MOVES_FILE = "max_1d_moves_1y.json"  # 1Y max 1-day gain/drop per ticker (from app2.py)

# Thresholds — mirrors the original Streamlit logic:
#   engulf_industry_count > 1   -> at least 2 tickers
#   botak_industry_count  > 2   -> at least 3 tickers
#   upper/lower wick count > 2  -> at least 3 tickers
#   volume cluster: qualifying_tickers >= 3
#   52w ATH cluster: qualifying_tickers >= 2
#   gap-up cluster: qualifying_tickers >= 2
ENGULF_MIN_PER_INDUSTRY = 2
BOTAK_MIN_PER_INDUSTRY = 3
UPPER_WICK_MIN_PER_INDUSTRY = 3
LOWER_WICK_MIN_PER_INDUSTRY = 3
VOLUME_MIN_PER_INDUSTRY = 3
ATH_MIN_PER_INDUSTRY = 2
GAP_MIN_PER_INDUSTRY = 2  # min tickers per industry to count as a gap-up cluster

# Volatility Z-score threshold (daily range vs its own 20-day mean/stdev)
VOLATILITY_Z_THRESHOLD = 2.0

# Liquidity filter applied to EVERY section (same as the KY Indicator):
#   price >= $20 and < $3000, and 50-day avg dollar volume >= $20M
#   (50-day avg volume of the prior 50 completed days x latest price).
LIQ_MIN_PRICE = 20
LIQ_MAX_PRICE = 3000
LIQ_MIN_DOLLAR_VOL_M = 20

# Minimum gap size (%) between yesterday's high and today's low for a
# bullish gap-up to be reported. 0 = report every gap, no matter how small.
# Bump this up (e.g. 1.0, 2.0) if the list gets noisy.
GAP_MIN_PCT = 1.0

# How far back to look when establishing each ticker's own record for the
# single-day highest % up-move and highest % down-move. Adjust as needed
# (e.g. "6mo", "2y", "5y") — longer = harder record to break, more meaningful.
# NOTE: this same "1y" window (record_dfs) is also reused as the 52-week
# lookback window for the 52W ATH cluster.
RECORD_LOOKBACK_PERIOD = "1y"

# How far back to look for Volume (50D avg) and Volatility (20D range Z-score)
# calculations — needs to comfortably cover a 50-day rolling window.
EXTENDED_LOOKBACK_PERIOD = "4mo"

MARKET_TZ = ZoneInfo("America/New_York")

# Volume: % of the 50D avg daily volume that must already have traded,
# depending on how far into the session the run is.
VOLUME_PCT_30MIN = 0.20   # runs within ~45 min of the open
VOLUME_PCT_60MIN = 0.35   # runs within ~90 min of the open
VOLUME_PCT_LATER = 0.60   # anything later

# Telegram's hard limit is 4096 chars per message; stay a bit under it.
TELEGRAM_MAX_CHARS = 4000

# Alert is sent as ONE picture. While validating the picture, also send the
# old text messages. Set to False to send the picture only.
# (If the picture fails, the text is always sent as a fallback.)
ALSO_SEND_TEXT = True

# Download retry behaviour for tickers that failed in the parallel batch.
DOWNLOAD_RETRY_ROUNDS = 2
DOWNLOAD_RETRY_SLEEP_SEC = 1.0

OHLCV_FIELDS = ["Open", "High", "Low", "Close", "Volume"]

# ------------------------------------------------------------------------
# MARKET HOURS GUARD
# ------------------------------------------------------------------------
def is_market_open_now() -> bool:
    """True on NYSE trading hours (weekday 9:30am-4:00pm ET).
    Does NOT account for market holidays — GitHub Actions will still fire
    on holidays, but this script will just find no fresh clusters and
    (harmlessly) do nothing since price data won't have moved."""
    now_et = datetime.datetime.now(MARKET_TZ)
    if now_et.weekday() >= 5:  # Sat=5, Sun=6
        return False
    open_t = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    close_t = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    return open_t <= now_et <= close_t


# ------------------------------------------------------------------------
# DATA + PATTERN DETECTION
# ------------------------------------------------------------------------
def _extract_ticker_df(raw, t):
    """Pull one ticker's OHLCV frame out of a yf.download() result.
    Handles both the MultiIndex layout (field, ticker) and the flat layout
    some yfinance versions return for a single ticker."""
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        df = pd.DataFrame({f: raw[f][t] for f in OHLCV_FIELDS})
    else:
        df = raw[OHLCV_FIELDS].copy()
    return df.dropna()


def _download_batch(tickers, period, threads=True):
    """One yf.download() call for `tickers`. Returns {ticker: DataFrame} for
    tickers with at least 2 valid rows. Tickers that failed are simply
    absent from the result (the caller decides whether to retry)."""
    if not tickers:
        return {}
    try:
        raw = yf.download(
            tickers,
            period=period,
            interval="1d",
            progress=False,
            auto_adjust=True,
            threads=threads,
        )
    except Exception as e:
        print(f"yf.download failed for {len(tickers)} tickers: {e}", file=sys.stderr)
        return {}

    dfs = {}
    for t in tickers:
        try:
            df = _extract_ticker_df(raw, t)
            if df is not None and len(df) >= 2:
                dfs[t] = df
        except Exception:
            continue
    return dfs


def download_data(tickers, period="5d"):
    """Download OHLCV data for `tickers` over `period` (daily interval).
    Returns {ticker: DataFrame} for tickers with at least 2 valid rows.

    The first pass is a fast multi-threaded batch. yfinance's threads can
    collide on its SQLite cache ("database is locked"), which randomly
    drops a ticker. Any ticker missing after the batch is retried
    sequentially (threads=False), which avoids the lock contention."""
    dfs = _download_batch(tickers, period, threads=True)

    missing = [t for t in tickers if t not in dfs]
    for attempt in range(1, DOWNLOAD_RETRY_ROUNDS + 1):
        if not missing:
            break
        print(f"Retry {attempt}/{DOWNLOAD_RETRY_ROUNDS} ({period}): "
              f"{len(missing)} missing ticker(s) -> {missing[:20]}"
              f"{' ...' if len(missing) > 20 else ''}")
        time.sleep(DOWNLOAD_RETRY_SLEEP_SEC)
        dfs.update(_download_batch(missing, period, threads=False))
        missing = [t for t in tickers if t not in dfs]

    if missing:
        print(f"Still missing after retries ({period}): {missing[:20]}"
              f"{' ...' if len(missing) > 20 else ''}")
    return dfs


def detect_botak_today(df: pd.DataFrame) -> bool:
    o = df["Open"].iloc[-1]
    h = df["High"].iloc[-1]
    c = df["Close"].iloc[-1]
    is_botak = abs(c - h) < 0.05 and c > o
    is_pct = c > o and ((c - o) / max(h - o, 0.001)) > 0.9
    return (is_botak or is_pct) and c > 20


def detect_engulfing_today(df: pd.DataFrame) -> bool:
    if len(df) < 2:
        return False
    o0, c0 = df["Open"].iloc[-1], df["Close"].iloc[-1]
    h1, l1 = df["High"].iloc[-2], df["Low"].iloc[-2]
    return bool((o0 < l1) and (c0 > h1) and (c0 > 20))


def detect_long_upper_wick_today(df: pd.DataFrame) -> bool:
    o = df["Open"].iloc[-1]
    h = df["High"].iloc[-1]
    l = df["Low"].iloc[-1]
    c = df["Close"].iloc[-1]
    rng = h - l
    if rng <= 0 or c <= 20:
        return False
    upper_wick = h - max(o, c)
    return (upper_wick / rng) > 0.5


def detect_long_lower_wick_today(df: pd.DataFrame) -> bool:
    o = df["Open"].iloc[-1]
    h = df["High"].iloc[-1]
    l = df["Low"].iloc[-1]
    c = df["Close"].iloc[-1]
    rng = h - l
    if rng <= 0 or c <= 20:
        return False
    lower_wick = min(o, c) - l
    return (lower_wick / rng) > 0.5

def detect_volume_cluster_today(df: pd.DataFrame) -> bool:
    """Today's volume so far is at least X% of the prior 50-day average
    daily volume (X depends on time since the open) AND price is up vs
    the prior close."""
    if len(df) < 51:
        return False
    vol = df["Volume"]
    close = df["Close"]

    avg_vol50 = vol.iloc[-51:-1].mean()   # prior 50 days, excludes today's partial bar
    if pd.isna(avg_vol50) or avg_vol50 <= 0:
        return False

    c_today = close.iloc[-1]
    c_prev = close.iloc[-2]
    if pd.isna(c_today) or pd.isna(c_prev) or c_prev == 0:
        return False
    if c_today <= 20:
        return False

    now_et = datetime.datetime.now(MARKET_TZ)
    open_t = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    minutes = (now_et - open_t).total_seconds() / 60

    if minutes <= 45:
        threshold = VOLUME_PCT_30MIN
    elif minutes <= 90:
        threshold = VOLUME_PCT_60MIN
    else:
        threshold = VOLUME_PCT_LATER

    is_vol_enough = vol.iloc[-1] >= avg_vol50 * threshold
    is_price_up = c_today > c_prev
    return bool(is_vol_enough and is_price_up)



def detect_52w_ath_today(df: pd.DataFrame) -> bool:
    """True if TODAY's Close is a new 52-week high closing price, i.e. it
    is the highest Close within the lookback window (df is expected to be
    the ~1y record_dfs history). Uses Close, NOT the candle's intraday High.
    Requires some minimum history so a ticker with only a couple of days
    of data doesn't trivially "make a new high"."""
    close = df["Close"].dropna()
    if len(close) < 20 or close.iloc[-1] <= 20:
        return False
    today_close = close.iloc[-1]
    return bool(today_close >= close.max())


def compute_volatility_hit(df: pd.DataFrame):
    """Daily-range Z-score (vs its own 20-day mean/stdev) — same formula as
    the Streamlit Volatility screen. Returns (z_score, pct_chg) if today's
    Z-score >= VOLATILITY_Z_THRESHOLD and price > 20, else None."""
    if len(df) < 22:
        return None

    high, low, close = df["High"], df["Low"], df["Close"]
    if close.iloc[-1] < 20:
        return None

    daily_range = 100 * (high / low - 1)
    avg_range = daily_range.rolling(20).mean()
    std_range = daily_range.rolling(20).std(ddof=1)

    z_series = (daily_range - avg_range) / std_range.replace(0, np.nan)
    z_today = z_series.iloc[-1]

    if pd.isna(z_today) or z_today < VOLATILITY_Z_THRESHOLD:
        return None

    if len(close) >= 2 and close.iloc[-2] != 0 and pd.notna(close.iloc[-2]):
        pct_chg = (close.iloc[-1] - close.iloc[-2]) / close.iloc[-2] * 100
    else:
        pct_chg = 0.0

    return round(float(z_today), 2), round(float(pct_chg), 2)


def detect_gap_up_today(df: pd.DataFrame):
    """Checks ONLY today's bar vs. yesterday's bar for a bullish gap-up —
    it does NOT walk back through past history looking for older gaps.

        Yesterday's High:      100
                                ↑ GAP ↑
        Today's Low:           102

    Since the gap is evaluated the same day it forms, it can't already be
    "filled" (filling would require a future day's price action), so no
    separate fill-check is needed. Returns a dict with gap details if
    today qualifies (gap size >= GAP_MIN_PCT and price > 20), else None.
    """
    if len(df) < 2:
        return None

    yesterday_high = df["High"].iloc[-2]
    today_low = df["Low"].iloc[-1]
    today_close = df["Close"].iloc[-1]

    if pd.isna(yesterday_high) or pd.isna(today_low) or today_close <= 20:
        return None

    if today_low <= yesterday_high:
        return None  # no gap today

    gap_low = float(yesterday_high)
    gap_high = float(today_low)
    gap_pct = (gap_high - gap_low) / gap_low * 100 if gap_low else 0.0
    if gap_pct < GAP_MIN_PCT:
        return None

    return {
        "gap_date": df.index[-1],
        "gap_low": gap_low,
        "gap_high": gap_high,
        "gap_pct": round(float(gap_pct), 2),
        "last_close": float(today_close),
    }


def build_industry_clusters(hits_set, min_count):
    clusters = {}
    for industry, tickers in INDUSTRIES.items():
        matched = sorted(t for t in tickers if t in hits_set and t in KNOWN_STOCKS)
        if len(matched) >= min_count:
            clusters[industry] = matched
    return clusters


def find_liquid_tickers(ext_dfs):
    """Tickers passing the liquidity filter: latest price $20..$3000 and
    50-day avg volume x latest price >= $20M. The volume average uses the
    prior 50 completed days (today's partial bar excluded, same as the
    Volume cluster), so it doesn't depend on how far into the session the
    run is. Tickers with fewer than 51 bars of history are excluded."""
    liquid = set()
    for t, df in ext_dfs.items():
        try:
            if len(df) < 51:
                continue
            price = float(df["Close"].iloc[-1])
            avg_vol50 = float(df["Volume"].iloc[-51:-1].mean())
            if pd.isna(price) or pd.isna(avg_vol50):
                continue
            dollar_vol_m = avg_vol50 * price / 1_000_000
            if LIQ_MIN_PRICE <= price < LIQ_MAX_PRICE and dollar_vol_m >= LIQ_MIN_DOLLAR_VOL_M:
                liquid.add(t)
        except Exception:
            continue
    return liquid


def find_multi_cluster_industries(*cluster_dicts):
    """Returns the set of industry names that appear in MORE THAN ONE of the
    given cluster dicts (e.g. an industry that clusters on both Engulfing
    and Volume the same day)."""
    counts = Counter()
    for d in cluster_dicts:
        for industry in d.keys():
            counts[industry] += 1
    return {industry for industry, c in counts.items() if c > 1}


def find_record_breakers(record_dfs):
    """
    For each ticker, compute its daily close-to-close % change history over
    RECORD_LOOKBACK_PERIOD. Split off TODAY's % change from the rest of the
    history, and check whether today's move is a NEW record (higher than
    every prior % up-move, or lower than every prior % down-move).

    Returns (new_up_records, new_down_records), each a dict:
        {ticker: {"today_pct": float, "prior_record_pct": float}}
    """
    new_up_records = {}
    new_down_records = {}

    for t, df in record_dfs.items():
        if df["Close"].iloc[-1] <= 20:
            continue
        pct_changes = df["Close"].pct_change().dropna() * 100  # vectorized
        if len(pct_changes) < 2:
            continue  # need at least 1 prior day + today to compare

        today_pct = pct_changes.iloc[-1]
        history = pct_changes.iloc[:-1]

        prior_max_up = history.max()
        prior_max_down = history.min()

        if today_pct > prior_max_up:
            new_up_records[t] = {
                "today_pct": today_pct,
                "prior_record_pct": prior_max_up,
            }

        if today_pct < prior_max_down:
            new_down_records[t] = {
                "today_pct": today_pct,
                "prior_record_pct": prior_max_down,
            }

    return new_up_records, new_down_records


def find_volatility_hits(ext_dfs):
    """Returns dict {ticker: {"z": float, "pct": float}} for every ticker
    whose today's daily-range Z-score >= VOLATILITY_Z_THRESHOLD."""
    hits = {}
    for t, df in ext_dfs.items():
        result = compute_volatility_hit(df)
        if result is not None:
            z, pct = result
            hits[t] = {"z": z, "pct": pct}
    return hits


def find_52w_ath_hits(record_dfs):
    """Returns the set of tickers whose Close today is a new 52-week high
    closing price, using the same 1y history downloaded for record_dfs
    (no separate download)."""
    return {t for t, df in record_dfs.items() if detect_52w_ath_today(df)}


def find_gap_up_hits(dfs):
    """Returns dict {ticker: {gap_date, gap_low, gap_high, gap_pct,
    last_close}} for every ticker whose TODAY's bar gapped up vs yesterday
    (today-only check — see detect_gap_up_today)."""
    hits = {}
    for t, df in dfs.items():
        result = detect_gap_up_today(df)
        if result is not None:
            hits[t] = result
    return hits


# ------------------------------------------------------------------------
# STATE (avoid re-emailing the exact same result set every 30 min)
# ------------------------------------------------------------------------
def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


# ------------------------------------------------------------------------
# 1Y MAX 1-DAY MOVE FILE (max_1d_moves_1y.json, produced by app2.py)
# ------------------------------------------------------------------------
def update_max_moves_file(record_dfs):
    """Refreshes MAX_MOVES_FILE from the ~1y history in record_dfs.

    Only COMPLETED daily bars are used (today's bar is dropped while the
    session is still open / just closed) so a half-finished day can't write a
    number that later turns out wrong. For each ticker the rolling 365-day
    max 1-day gain / drop is recomputed, which covers both cases:
      - a new gain/drop larger than the stored one  -> stored value replaced
      - the stored gain/drop date fell out of the window -> next best value
    The file is rewritten only if at least one number or date changed.
    Tickers that failed to download keep their existing entry.
    """
    if not os.path.exists(MAX_MOVES_FILE):
        print(f"{MAX_MOVES_FILE} not found — skipping 1Y max-move update.")
        return False

    with open(MAX_MOVES_FILE) as f:
        data = json.load(f)
    entries = data.setdefault("tickers", {})
    window_days = int(data.get("window_days", 365))

    now_et = datetime.datetime.now(MARKET_TZ)
    today_et = pd.Timestamp(now_et.date())
    # Treat today's bar as final only after the close (+15 min settle time).
    today_final = now_et.weekday() < 5 and now_et.hour * 60 + now_et.minute >= 16 * 60 + 15

    changed = []
    for t, df in record_dfs.items():
        close = df["Close"].dropna()
        close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
        if not today_final:
            close = close[close.index < today_et]
        if len(close) < 3:
            continue

        pct = close.pct_change().dropna() * 100
        last_date = close.index[-1]
        win_start = last_date - pd.Timedelta(days=window_days)
        pct = pct[pct.index > win_start]
        if pct.empty:
            continue

        new = {
            "max_1d_gain_pct": round(float(pct.max()), 2),
            "gain_date": pct.idxmax().strftime("%Y-%m-%d"),
            "max_1d_drop_pct": round(float(pct.min()), 2),
            "drop_date": pct.idxmin().strftime("%Y-%m-%d"),
            "window_start": (win_start + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "last_close_date": last_date.strftime("%Y-%m-%d"),
            "last_close": round(float(close.iloc[-1]), 4),
        }

        old = entries.get(t)
        keys = ("max_1d_gain_pct", "gain_date", "max_1d_drop_pct", "drop_date")
        if old is None or any(old.get(k) != new[k] for k in keys):
            changed.append(
                f"{t}: gain {old and old.get('max_1d_gain_pct')} -> {new['max_1d_gain_pct']}, "
                f"drop {old and old.get('max_1d_drop_pct')} -> {new['max_1d_drop_pct']}"
            )
        entries[t] = new  # always refresh last_close / window_start

    if not changed:
        print("1Y max-move file: no new max gain/drop numbers.")
        return False

    data["generated_at"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data["as_of"] = max(e["last_close_date"] for e in entries.values())
    data["tickers"] = dict(sorted(entries.items()))
    with open(MAX_MOVES_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"1Y max-move file updated ({len(changed)} tickers):")
    for line in changed:
        print("  " + line)
    return True


# ------------------------------------------------------------------------
# TELEGRAM
# ------------------------------------------------------------------------
def esc(value) -> str:
    """HTML-escape a value for safe use inside a Telegram HTML-mode message."""
    return html.escape(str(value))


def industry_label(industry: str, multi_cluster_industries: set) -> str:
    """Industry name, HTML-escaped, underlined if it appears in more than
    one cluster type today."""
    name = esc(industry)
    if industry in multi_cluster_industries:
        return f"<u>{name}</u>"
    return name


def split_message(text: str, limit: int = TELEGRAM_MAX_CHARS) -> list:
    """Split `text` into chunks of at most `limit` characters, breaking on
    line boundaries so HTML tags (which never span lines in this script)
    are never cut in half. A single line longer than `limit` (e.g. a huge
    ticker roll-up) is broken at a ", " boundary instead."""
    chunks, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            cut = line.rfind(", ", 0, limit)
            cut = cut + 1 if cut > 0 else limit
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:cut])
            line = line[cut:].lstrip()
        if cur and len(cur) + 1 + len(line) > limit:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


def send_telegram(text: str):
    """Send `text` to Telegram, split into multiple messages if needed.
    On a failed request, prints Telegram's error body (the 400 reason is
    otherwise hidden by raise_for_status) and then raises."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    chunks = split_message(text)
    for i, chunk in enumerate(chunks, start=1):
        resp = requests.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk,
                "parse_mode": "HTML",
            },
            timeout=15,
        )
        if not resp.ok:
            print(
                f"Telegram error on chunk {i}/{len(chunks)} "
                f"({len(chunk)} chars): {resp.status_code} {resp.text}",
                file=sys.stderr,
            )
            resp.raise_for_status()
        if i < len(chunks):
            time.sleep(0.5)  # stay well under Telegram's rate limits


# ------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------
def main():
    if not INDUSTRIES or not KNOWN_STOCKS:
        print("ERROR: config.py is still empty. Paste your INDUSTRIES dict "
              "and KNOWN_STOCKS list before running.", file=sys.stderr)
        sys.exit(1)

    all_tickers = sorted(set(KNOWN_STOCKS))

    if not is_market_open_now():
        # Outside market hours: skip the Telegram scan, but still refresh the
        # 1Y max-move file (this is the run that picks up the day's final bar).
        print("Market closed right now (ET) — skipping scan, updating 1Y max-move file only.")
        print(f"Downloading {RECORD_LOOKBACK_PERIOD} history for 1Y max-move update...")
        update_max_moves_file(download_data(all_tickers, period=RECORD_LOOKBACK_PERIOD))
        return

    print(f"Downloading data for {len(all_tickers)} tickers...")
    dfs = download_data(all_tickers, period="5d")
    print(f"Got data for {len(dfs)} tickers.")

    print(f"Downloading {EXTENDED_LOOKBACK_PERIOD} history for volume/volatility checks...")
    ext_dfs = download_data(all_tickers, period=EXTENDED_LOOKBACK_PERIOD)
    print(f"Got extended-lookback data for {len(ext_dfs)} tickers.")

    print(f"Downloading {RECORD_LOOKBACK_PERIOD} history for record check...")
    record_dfs = download_data(all_tickers, period=RECORD_LOOKBACK_PERIOD)
    print(f"Got record-lookback data for {len(record_dfs)} tickers.")

    # Keep max_1d_moves_1y.json current (completed bars only).
    update_max_moves_file(record_dfs)

    # Liquidity gate for every section below: price $20..$3000 and
    # 50-day avg dollar volume >= $20M (uses the 4mo ext_dfs download).
    liquid = find_liquid_tickers(ext_dfs)
    print(f"{len(liquid)} tickers pass the liquidity filter "
          f"(${LIQ_MIN_PRICE}-${LIQ_MAX_PRICE}, 50D avg $vol >= ${LIQ_MIN_DOLLAR_VOL_M}M).")

    botak_hits = {t for t, df in dfs.items() if t in liquid and detect_botak_today(df)}
    engulf_hits = {t for t, df in dfs.items() if t in liquid and detect_engulfing_today(df)}
    upper_wick_hits = {t for t, df in dfs.items() if t in liquid and detect_long_upper_wick_today(df)}
    lower_wick_hits = {t for t, df in dfs.items() if t in liquid and detect_long_lower_wick_today(df)}
    volume_hits = {t for t, df in ext_dfs.items() if t in liquid and detect_volume_cluster_today(df)}
    # Reuses record_dfs (already downloaded above) — no extra download.
    ath_hits = find_52w_ath_hits(record_dfs) & liquid
    # Gap-up check only needs today + yesterday, so the "dfs" (5d) download
    # is enough — no need for the 1y record_dfs history here anymore.
    gap_up_hits = {t: v for t, v in find_gap_up_hits(dfs).items() if t in liquid}

    botak_clusters = build_industry_clusters(botak_hits, BOTAK_MIN_PER_INDUSTRY)
    engulf_clusters = build_industry_clusters(engulf_hits, ENGULF_MIN_PER_INDUSTRY)
    upper_wick_clusters = build_industry_clusters(upper_wick_hits, UPPER_WICK_MIN_PER_INDUSTRY)
    lower_wick_clusters = build_industry_clusters(lower_wick_hits, LOWER_WICK_MIN_PER_INDUSTRY)
    volume_clusters = build_industry_clusters(volume_hits, VOLUME_MIN_PER_INDUSTRY)
    ath_clusters = build_industry_clusters(ath_hits, ATH_MIN_PER_INDUSTRY)
    gap_up_clusters = build_industry_clusters(set(gap_up_hits.keys()), GAP_MIN_PER_INDUSTRY)

    # Industries that show up in more than one cluster type today get
    # underlined in the Telegram message.
    multi_cluster_industries = find_multi_cluster_industries(
        engulf_clusters,
        botak_clusters,
        upper_wick_clusters,
        lower_wick_clusters,
        volume_clusters,
        ath_clusters,
        gap_up_clusters,
    )

    new_up_records, new_down_records = find_record_breakers(
        {t: df for t, df in record_dfs.items() if t in liquid}
    )
    volatility_hits = find_volatility_hits(
        {t: df for t, df in ext_dfs.items() if t in liquid}
    )

    if (
        not botak_clusters
        and not engulf_clusters
        and not upper_wick_clusters
        and not lower_wick_clusters
        and not volume_clusters
        and not new_up_records
        and not new_down_records
        and not volatility_hits
        and not ath_clusters
        and not gap_up_clusters
    ):
        print("No clusters or record breakers found this run.")
        return

    now_et = datetime.datetime.now(MARKET_TZ)
    today_str = now_et.strftime("%Y-%m-%d")
    sig = json.dumps(
        {
            "botak": botak_clusters,
            "engulf": engulf_clusters,
            "upper_wick": upper_wick_clusters,
            "lower_wick": lower_wick_clusters,
            "volume": volume_clusters,
            "up_records": sorted(new_up_records.keys()),
            "down_records": sorted(new_down_records.keys()),
            "volatility": sorted(volatility_hits.keys()),
            "ath": ath_clusters,
            "gap_ups": gap_up_clusters,
        },
        sort_keys=True,
    )

    state = load_state()
    if state.get("date") == today_str and state.get("sig") == sig:
        print("Identical results to the last alert sent today — skipping duplicate email.")
        return

    # build a short count header ("is" style) and include the detailed blocks below
    summary = [
        f"🐳 {len(engulf_clusters)} Engulfing",
        f"🧑‍🦲 {len(botak_clusters)} Botak",
        f"✅ {len(lower_wick_clusters)} Long Bottom Wick",
        f"❌ {len(upper_wick_clusters)} Long Upper Wick",
        f"📊 {len(volume_clusters)} Volume",
        f"🕳️ {len(gap_up_clusters)} Unfilled Gap Up",
        f"🏔️ {len(ath_clusters)} 52W ATH",
        f"📈 {len(new_up_records)} New Up Records",
        f"📉 {len(new_down_records)} New Down Records",
        f"⚡ {len(volatility_hits)} Volatility Z-Score",
        "",
    ]

    details = []

    # Every ticker printed in the sections below, in display order, once.
    displayed_tickers = []
    seen_tickers = set()

    def record_displayed(tickers):
        """Remember tickers in the exact order they appear in the message."""
        for t in tickers:
            if t not in seen_tickers:
                seen_tickers.add(t)
                displayed_tickers.append(t)

    if engulf_clusters:
        details.append(f"🐳 ENGULFING ({len(engulf_clusters)} industries):")
        for ind, tickers in sorted(engulf_clusters.items()):
            label = industry_label(ind, multi_cluster_industries)
            details.append(f"  {label}: {esc(', '.join(tickers))}")
            record_displayed(tickers)
        details.append("")

    if botak_clusters:
        details.append(f"🧑‍🦲 BOTAK ({len(botak_clusters)} industries):")
        for ind, tickers in sorted(botak_clusters.items()):
            label = industry_label(ind, multi_cluster_industries)
            details.append(f"  {label} = {esc(', '.join(tickers))}")
            record_displayed(tickers)
        details.append("")

    if lower_wick_clusters:
        details.append(f"✅ LONG BOTTOM WICK ({len(lower_wick_clusters)} industries):")
        for ind, tickers in sorted(lower_wick_clusters.items()):
            label = industry_label(ind, multi_cluster_industries)
            details.append(f"  {label}: {esc(', '.join(tickers))}")
            record_displayed(tickers)
        details.append("")

    if upper_wick_clusters:
        details.append(f"❌ LONG UPPER WICK ({len(upper_wick_clusters)} industries):")
        for ind, tickers in sorted(upper_wick_clusters.items()):
            label = industry_label(ind, multi_cluster_industries)
            details.append(f"  {label}: {esc(', '.join(tickers))}")
            record_displayed(tickers)
        details.append("")

    if volume_clusters:
        details.append(f"📊 VOLUME ({len(volume_clusters)} industries):")
        for ind, tickers in sorted(volume_clusters.items()):
            label = industry_label(ind, multi_cluster_industries)
            details.append(f"  {label}: {esc(', '.join(tickers))}")
            record_displayed(tickers)
        details.append("")

    # Unfilled Gap Up — now clustered by industry, same style as
    # Botak/Engulfing/etc. Each ticker also shows its gap % for context.
    if gap_up_clusters:
        details.append(f"🕳️ UNFILLED GAP UP ({len(gap_up_clusters)} industries):")
        for ind, tickers in sorted(gap_up_clusters.items()):
            label = industry_label(ind, multi_cluster_industries)
            ticker_strs = [
                f"{esc(t)} (+{gap_up_hits[t]['gap_pct']:.2f}%)" for t in tickers
            ]
            details.append(f"  {label}: {', '.join(ticker_strs)}")
            record_displayed(tickers)
        details.append("")

    if ath_clusters:
        details.append(f"🏔️ 52W ATH ({len(ath_clusters)} industries):")
        for ind, tickers in sorted(ath_clusters.items()):
            label = industry_label(ind, multi_cluster_industries)
            details.append(f"  {label}: {esc(', '.join(tickers))}")
            record_displayed(tickers)
        details.append("")

    if new_up_records:
        details.append(
            f"📈 NEW {RECORD_LOOKBACK_PERIOD} HIGH DAY % UP RECORDS ({len(new_up_records)} tickers):"
        )
        for t, info in sorted(new_up_records.items(), key=lambda x: -x[1]["today_pct"]):
            details.append(
                f"  {esc(t)}: today +{info['today_pct']:.2f}% "
                f"(prior record +{info['prior_record_pct']:.2f}%)"
            )
            record_displayed([t])
        details.append("")

    if new_down_records:
        details.append(
            f"📉 NEW {RECORD_LOOKBACK_PERIOD} HIGH DAY % DROP RECORDS ({len(new_down_records)} tickers):"
        )
        for t, info in sorted(new_down_records.items(), key=lambda x: x[1]["today_pct"]):
            details.append(
                f"  {esc(t)}: today {info['today_pct']:.2f}% "
                f"(prior record {info['prior_record_pct']:.2f}%)"
            )
            record_displayed([t])
        details.append("")

    if volatility_hits:
        # ">=" must be HTML-escaped (&gt;=) because the message uses HTML parse mode.
        details.append(
            f"⚡ VOLATILITY Z-SCORE &gt;= {VOLATILITY_Z_THRESHOLD} ({len(volatility_hits)} tickers):"
        )
        for t, info in sorted(volatility_hits.items(), key=lambda x: -x[1]["z"]):
            sign = "+" if info["pct"] >= 0 else ""
            details.append(
                f"  {esc(t)}: z={info['z']:.2f} ({sign}{info['pct']:.2f}%)"
            )
            record_displayed([t])
        details.append("")

    # Top-of-message ticker roll-up: every ticker shown below, once,
    # in display order, comma separated.
    header = []
    if displayed_tickers:
        header.append(f"🧾 ALL TICKERS ({len(displayed_tickers)}):")
        header.append(esc(", ".join(displayed_tickers)))
        header.append("————————————")
        header.append("")

    subject = (
        f"Cluster Alert: {len(engulf_clusters)} Engulfing / "
        f"{len(botak_clusters)} Botak / "
        f"{len(lower_wick_clusters)} LowerWick / "
        f"{len(upper_wick_clusters)} UpperWick / "
        f"{len(volume_clusters)} Volume / "
        f"{len(gap_up_clusters)} Gap-Up / "
        f"{len(ath_clusters)} 52W-ATH / "
        f"{len(new_up_records)} Up-Records / "
        f"{len(new_down_records)} Down-Records / "
        f"{len(volatility_hits)} Volatility"
    )

    # compose the Telegram message (send_telegram splits it if it's too long)
    body = "\n".join(header + summary + details)

    # Send everything as ONE image (sections laid out as cards). If the
    # image can't be built/sent for any reason, fall back to plain text.
    try:
        method = send_telegram_image(
            TELEGRAM_BOT_TOKEN,
            TELEGRAM_CHAT_ID,
            body,
            title="Cluster Scanner",
            subtitle=now_et.strftime("%a %d %b %Y  %H:%M ET"),
        )
        print(f"Telegram image sent ({method}):", subject)
        image_ok = True
    except Exception as e:
        print(f"Image send failed ({e}) — falling back to text.", file=sys.stderr)
        image_ok = False

    if ALSO_SEND_TEXT or not image_ok:
        send_telegram(body)
        print("Telegram text sent:", subject)

    save_state({"date": today_str, "sig": sig})


if __name__ == "__main__":
    main()
