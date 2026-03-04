"""
Feature Engineering

Compute technical indicators (MACD, RSI) and astronomical features.
"""

import pandas as pd
import numpy as np
import ta
from .config import H


def compute_technical_features(df):
    """
    Compute technical indicators: MACD, RSI.

    Parameters
    ----------
    df : pd.DataFrame
        Must have 'Close' column

    Returns
    -------
    pd.DataFrame
        DataFrame with added MACD, MACD_hist, RSI columns
    """
    data = df.copy()
    c = data["Close"]

    # Moving averages
    data["MA50"] = c.rolling(50).mean()
    data["MA200"] = c.rolling(200).mean()

    # MACD (12, 26, 9)
    macd_obj = ta.trend.MACD(c, window_slow=26, window_fast=12, window_sign=9)
    data["MACD"] = macd_obj.macd()
    data["MACD_hist"] = macd_obj.macd_diff()

    # RSI (14)
    data["RSI"] = ta.momentum.RSIIndicator(c, window=14).rsi()

    # Daily returns and rolling volatility
    data["daily_ret"] = c.pct_change()
    data["roll_vol"] = data["daily_ret"].rolling(20).std()

    return data


def add_astronomical_features(data, astro_df):
    """
    Merge astronomical features into technical data.

    Parameters
    ----------
    data : pd.DataFrame
        Technical features (indexed by Date)
    astro_df : pd.DataFrame
        Astronomical features (indexed by Date)

    Returns
    -------
    pd.DataFrame
        Merged dataframe with both technical and astronomical features
    """
    return data.join(astro_df, how="left")


def compute_target(data, horizon=None):
    """
    Define target: bullish regime occurs in next H days.

    A forward return > 0 means the price increased in the next H days.

    Parameters
    ----------
    data : pd.DataFrame
        Must have 'Close' column
    horizon : int, optional
        Forward horizon in days. Defaults to H config.

    Returns
    -------
    pd.DataFrame
        DataFrame with added 'fwd_ret' and 'Target' columns
    """
    if horizon is None:
        horizon = H

    df = data.copy()
    c = df["Close"]

    # Forward return
    df["fwd_ret"] = c.shift(-horizon) / c - 1

    # Binary target: 1 if positive return in next H days
    df["Target"] = (df["fwd_ret"] > 0).astype(int)

    return df


def prepare_dataset(market_data, astro_data):
    """
    Full pipeline: load technical, add astro, compute target, drop NaNs.

    Parameters
    ----------
    market_data : pd.DataFrame
        Raw market data (Date, Ticker, Close)
    astro_data : pd.DataFrame
        Astronomical features (indexed by Date)

    Returns
    -------
    pd.DataFrame
        Complete dataset ready for modeling
    """
    # Process each ticker separately
    panels = []

    for ticker in market_data["Ticker"].unique():
        # Filter by ticker and set date as index
        df = market_data[market_data["Ticker"] == ticker].copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").set_index("Date")

        # Technical features
        df = compute_technical_features(df)

        # Merge astro features
        df = add_astronomical_features(df, astro_data)

        # Compute target
        df = compute_target(df)

        # Add ticker back
        df["Ticker"] = ticker

        # Drop NaNs
        panels.append(df.dropna())

    # Combine all tickers
    full_data = pd.concat(panels)

    print(
        f"✅  Combined dataset: {len(full_data):,} rows  •  Columns: {full_data.shape[1]}")

    return full_data
