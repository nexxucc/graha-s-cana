"""
Data Loading and Ephemeris Initialization

Handles downloading market data, loading ephemeris files, and basic preprocessing.
"""

import os
import subprocess
import pandas as pd
import yfinance as yf
from skyfield.api import load
from skyfield.framelib import ecliptic_frame
from datetime import timezone
import numpy as np
from .config import (
    TICKERS, START_DATE, EPHEMERIS_FILE
)


def download_ephemeris():
    """Download de421.bsp ephemeris file if not present."""
    if not os.path.exists(EPHEMERIS_FILE):
        print(f"📥  Downloading ephemeris file: {EPHEMERIS_FILE}")
        url = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de421.bsp"
        try:
            subprocess.check_call(["wget", "-q", url])
            print(f"✅  Ephemeris file downloaded")
        except Exception as e:
            print(f"⚠️  Warning: Could not download ephemeris: {e}")
    else:
        print(f"✅  Ephemeris file found locally")


def load_ephemeris():
    """
    Load Skyfield ephemeris and timescale.

    Returns
    -------
    tuple
        (ephemeris, timescale, earth, sun, moon)
    """
    download_ephemeris()
    eph = load(EPHEMERIS_FILE)
    ts = load.timescale()
    earth = eph["earth"]
    sun_body = eph["sun"]
    moon_body = eph["moon"]

    return eph, ts, earth, sun_body, moon_body


def download_market_data(tickers=None, start=None, end=None):
    """
    Download market data from Yahoo Finance.

    Parameters
    ----------
    tickers : list, optional
        List of ticker symbols. Defaults to TICKERS config.
    start : str, optional
        Start date (YYYY-MM-DD). Defaults to START_DATE config.
    end : str, optional
        End date (YYYY-MM-DD). Defaults to today.

    Returns
    -------
    pd.DataFrame
        Market data with columns [Date, Ticker, Close]
    """
    if tickers is None:
        tickers = TICKERS
    if start is None:
        start = START_DATE

    print(f"\n📥  Downloading market data …")
    raw = yf.download(tickers, start=start, end=end, progress=False)

    # Handle MultiIndex from yfinance
    if isinstance(raw.columns, pd.MultiIndex):
        close_wide = raw["Close"]
    else:
        close_wide = raw[["Close"]]

    # Convert to long format
    frames = []
    for tk in (close_wide.columns if isinstance(close_wide.columns, pd.Index)
               else [close_wide.name]):
        tmp = close_wide[[tk]].dropna().rename(columns={tk: "Close"})
        tmp["Ticker"] = tk
        tmp.index.name = "Date"
        frames.append(tmp.reset_index())

    market = pd.concat(frames, ignore_index=True)
    market["Date"] = pd.to_datetime(market["Date"]).dt.tz_localize(None)

    print(f"✅  {len(market):,} rows  •  Tickers: {market['Ticker'].nunique()}")

    return market


def get_astro_features_for_dates(dates_list, earth, sun_body, moon_body, ts):
    """
    Compute astronomical features for a list of dates.

    Parameters
    ----------
    dates_list : list
        List of datetime objects
    earth : skyfield body
        Earth ephemeris body
    sun_body : skyfield body
        Sun ephemeris body
    moon_body : skyfield body
        Moon ephemeris body
    ts : skyfield timescale
        Skyfield timescale object

    Returns
    -------
    pd.DataFrame
        Astronomical features (sin/cos embeddings, Nakshatra index)
    """
    # Convert to UTC timezone-aware
    aware = [d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d
             for d in dates_list]
    t = ts.from_datetimes(aware)

    # Geocentric ecliptic longitudes
    sun_lon = earth.at(t).observe(
        sun_body).apparent().frame_latlon(ecliptic_frame)[1]
    moon_lon = earth.at(t).observe(
        moon_body).apparent().frame_latlon(ecliptic_frame)[1]

    sun_deg = sun_lon.degrees % 360
    moon_deg = moon_lon.degrees % 360

    sun_rad = np.deg2rad(sun_deg)
    moon_rad = np.deg2rad(moon_deg)

    # Moon-Sun separation
    sep_rad = np.deg2rad((moon_deg - sun_deg) % 360)

    # Nakshatra (27 lunar mansions, 360/27 = 13.33° each)
    nak_idx = np.floor(moon_deg / (360 / 27)).astype(int)

    # Create feature dataframe
    astro = pd.DataFrame({
        "moon_sin": np.sin(moon_rad),
        "moon_cos": np.cos(moon_rad),
        "sun_sin": np.sin(sun_rad),
        "sun_cos": np.cos(sun_rad),
        "sep_sin": np.sin(sep_rad),
        "sep_cos": np.cos(sep_rad),
        "nak_sin": np.sin(2 * np.pi * nak_idx / 27),
        "nak_cos": np.cos(2 * np.pi * nak_idx / 27),
        "nak_raw": nak_idx,
    }, index=pd.DatetimeIndex(dates_list))

    return astro


def train_test_split_temporal(data, train_frac=0.70):
    """
    Split data into train and test sets based on temporal order (no shuffling).

    Parameters
    ----------
    data : pd.DataFrame
        Full dataset
    train_frac : float
        Fraction for training set

    Returns
    -------
    tuple
        (train_df, test_df, split_date)
    """
    all_dates = sorted(data.index.unique())
    split_idx = int(len(all_dates) * train_frac)
    split_date = all_dates[split_idx]

    train = data.loc[data.index <= split_date]
    test = data.loc[data.index > split_date].copy()

    return train, test, split_date
