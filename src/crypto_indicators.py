"""
Technical indicator calculations for crypto analysis.
"""

import pandas as pd
import numpy as np


def calculate_emas(df, span_50=50, span_200=200):
    """
    Calculate exponential moving averages.
    
    Args:
        df: DataFrame with 'Close' column
        span_50: Window for 50-day EMA (default 50)
        span_200: Window for 200-day EMA (default 200)
    
    Returns:
        DataFrame with EMA_50 and EMA_200 columns added
    """
    df = df.copy()
    df["EMA_50"] = df["Close"].ewm(span=span_50, adjust=False).mean()
    df["EMA_200"] = df["Close"].ewm(span=span_200, adjust=False).mean()
    return df


def calculate_bollinger_bands(df, window=20, num_std=2):
    """
    Calculate Bollinger Bands.
    
    Args:
        df: DataFrame with 'Close' column
        window: Rolling window for SMA (default 20)
        num_std: Number of standard deviations (default 2)
    
    Returns:
        DataFrame with SMA_20, Upper_BB, and Lower_BB columns added
    """
    df = df.copy()
    df["SMA_20"] = df["Close"].rolling(window=window).mean()
    df["STD_20"] = df["Close"].rolling(window=window).std()
    df["Upper_BB"] = df["SMA_20"] + (df["STD_20"] * num_std)
    df["Lower_BB"] = df["SMA_20"] - (df["STD_20"] * num_std)
    return df


def calculate_rsi(df, window=14):
    """
    Calculate Relative Strength Index.
    
    Args:
        df: DataFrame with 'Close' column
        window: RSI period (default 14)
    
    Returns:
        DataFrame with RSI column added
    """
    df = df.copy()
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=window, min_periods=1).mean()
    avg_loss = loss.rolling(window=window, min_periods=1).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def calculate_macd(df, fast=12, slow=26, signal=9):
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Args:
        df: DataFrame with 'Close' column
        fast: Fast EMA window (default 12)
        slow: Slow EMA window (default 26)
        signal: Signal line EMA window (default 9)
    
    Returns:
        DataFrame with MACD, MACD_Signal, and MACD_Hist columns added
    """
    df = df.copy()
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


def calculate_correlation(series1, series2):
    """
    Calculate correlation between two price series.
    
    Args:
        series1: First price series
        series2: Second price series
    
    Returns:
        Correlation coefficient
    """
    df = pd.DataFrame({"s1": series1, "s2": series2})
    return df.dropna().corr().iloc[0, 1]


def get_current_metrics(df):
    """
    Get the latest technical metrics.
    
    Args:
        df: DataFrame with all technical indicators
    
    Returns:
        Dictionary with latest metrics
    """
    return {
        "price": df["Close"].iloc[-1],
        "ema_200": df["EMA_200"].iloc[-1],
        "rsi": df["RSI"].iloc[-1],
        "lower_bb": df["Lower_BB"].iloc[-1],
        "upper_bb": df["Upper_BB"].iloc[-1],
    }
