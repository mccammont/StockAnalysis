"""
Tests for crypto analysis technical indicators.
"""

import pytest
import pandas as pd
import numpy as np
from src.crypto_indicators import (
    calculate_emas,
    calculate_bollinger_bands,
    calculate_rsi,
    calculate_macd,
    calculate_correlation,
    get_current_metrics,
)


@pytest.fixture
def sample_prices():
    """Create a sample price series for testing."""
    # Simple price data that increases linearly
    prices = pd.Series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109] * 5)
    df = pd.DataFrame({"Close": prices})
    df.index = pd.date_range(start="2023-01-01", periods=len(df))
    return df


@pytest.fixture
def volatile_prices():
    """Create a volatile price series for testing."""
    # More volatility for testing Bollinger Bands and RSI
    prices = [100, 102, 98, 105, 97, 110, 95, 115, 90, 120,
              100, 105, 100, 110, 100, 115, 100, 120, 100, 125] * 2
    df = pd.DataFrame({"Close": prices})
    df.index = pd.date_range(start="2023-01-01", periods=len(df))
    return df


class TestEMA:
    def test_ema_calculation(self, sample_prices):
        """Test that EMA is calculated and added to DataFrame."""
        result = calculate_emas(sample_prices)
        assert "EMA_50" in result.columns
        assert "EMA_200" in result.columns
        assert len(result) == len(sample_prices)

    def test_ema_values_in_range(self, sample_prices):
        """Test that EMA values are between min and max of prices."""
        result = calculate_emas(sample_prices)
        min_price = sample_prices["Close"].min()
        max_price = sample_prices["Close"].max()
        
        # After warm-up period, EMA should be between min and max
        valid_ema = result["EMA_50"].iloc[25:]  # After 25-period warm-up
        assert valid_ema.min() >= min_price * 0.99
        assert valid_ema.max() <= max_price * 1.01

    def test_custom_spans(self, sample_prices):
        """Test EMA with custom span values."""
        result = calculate_emas(sample_prices, span_50=30, span_200=100)
        assert "EMA_50" in result.columns
        assert "EMA_200" in result.columns
        # Both should exist even with custom spans
        assert not result["EMA_50"].isna().all()


class TestBollingerBands:
    def test_bollinger_bands_creation(self, sample_prices):
        """Test that Bollinger Bands are calculated."""
        result = calculate_bollinger_bands(sample_prices)
        assert "SMA_20" in result.columns
        assert "Upper_BB" in result.columns
        assert "Lower_BB" in result.columns

    def test_bollinger_bands_relationship(self, sample_prices):
        """Test that Upper BB > SMA > Lower BB."""
        result = calculate_bollinger_bands(sample_prices)
        # After warm-up, upper should be above lower
        valid_idx = result["Upper_BB"].notna().idxmax()
        assert (result.loc[valid_idx:, "Upper_BB"] >= result.loc[valid_idx:, "SMA_20"]).all()
        assert (result.loc[valid_idx:, "SMA_20"] >= result.loc[valid_idx:, "Lower_BB"]).all()

    def test_custom_window_and_std(self, sample_prices):
        """Test Bollinger Bands with custom parameters."""
        result = calculate_bollinger_bands(sample_prices, window=10, num_std=1.5)
        assert "SMA_20" in result.columns
        # With smaller window, standard deviation band should be narrower


class TestRSI:
    def test_rsi_creation(self, volatile_prices):
        """Test that RSI is calculated."""
        result = calculate_rsi(volatile_prices)
        assert "RSI" in result.columns
        assert len(result) == len(volatile_prices)

    def test_rsi_bounds(self, volatile_prices):
        """Test that RSI values are between 0 and 100."""
        result = calculate_rsi(volatile_prices)
        # After warm-up period
        valid_rsi = result["RSI"].iloc[14:].dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()

    def test_rsi_with_uptrend(self):
        """Test RSI with strong uptrend (should be high)."""
        prices = pd.Series(range(1, 51))  # Strong uptrend
        df = pd.DataFrame({"Close": prices})
        df.index = pd.date_range(start="2023-01-01", periods=len(df))
        result = calculate_rsi(df)
        # RSI should be high for uptrend
        assert result["RSI"].iloc[-1] > 70

    def test_rsi_with_downtrend(self):
        """Test RSI with strong downtrend (should be low)."""
        prices = pd.Series(range(50, 0, -1))  # Strong downtrend
        df = pd.DataFrame({"Close": prices})
        df.index = pd.date_range(start="2023-01-01", periods=len(df))
        result = calculate_rsi(df)
        # RSI should be low for downtrend
        assert result["RSI"].iloc[-1] < 30


class TestMACD:
    def test_macd_creation(self, sample_prices):
        """Test that MACD is calculated."""
        result = calculate_macd(sample_prices)
        assert "MACD" in result.columns
        assert "MACD_Signal" in result.columns
        assert "MACD_Hist" in result.columns

    def test_macd_histogram_relationship(self, sample_prices):
        """Test that MACD_Hist = MACD - Signal."""
        result = calculate_macd(sample_prices)
        # Check the relationship (allowing for floating point errors)
        diff = (result["MACD_Hist"] - (result["MACD"] - result["MACD_Signal"])).abs()
        assert diff.dropna().max() < 1e-10

    def test_custom_macd_params(self, sample_prices):
        """Test MACD with custom parameters."""
        result = calculate_macd(sample_prices, fast=10, slow=24, signal=8)
        assert "MACD" in result.columns


class TestCorrelation:
    def test_correlation_calculation(self):
        """Test correlation between two identical series."""
        series1 = pd.Series([1, 2, 3, 4, 5])
        series2 = pd.Series([1, 2, 3, 4, 5])
        corr = calculate_correlation(series1, series2)
        assert abs(corr - 1.0) < 0.01  # Should be 1.0

    def test_negative_correlation(self):
        """Test correlation between inverse series."""
        series1 = pd.Series([1, 2, 3, 4, 5])
        series2 = pd.Series([5, 4, 3, 2, 1])
        corr = calculate_correlation(series1, series2)
        assert corr < -0.9  # Should be close to -1.0

    def test_correlation_with_nan(self):
        """Test correlation handles NaN values."""
        series1 = pd.Series([1, 2, np.nan, 4, 5])
        series2 = pd.Series([np.nan, 2, 3, 4, 5])
        corr = calculate_correlation(series1, series2)
        # Should still calculate with common non-NaN points
        assert not np.isnan(corr)


class TestCurrentMetrics:
    def test_get_current_metrics(self, sample_prices):
        """Test getting current metrics from full indicator DataFrame."""
        # Add all indicators
        df = calculate_emas(sample_prices)
        df = calculate_bollinger_bands(df)
        df = calculate_rsi(df)
        
        metrics = get_current_metrics(df)
        
        assert "price" in metrics
        assert "ema_200" in metrics
        assert "rsi" in metrics
        assert "lower_bb" in metrics
        assert "upper_bb" in metrics
        assert metrics["price"] == df["Close"].iloc[-1]

    def test_metrics_are_numbers(self, sample_prices):
        """Test that all metrics are numeric."""
        df = calculate_emas(sample_prices)
        df = calculate_bollinger_bands(df)
        df = calculate_rsi(df)
        
        metrics = get_current_metrics(df)
        
        for key, value in metrics.items():
            assert isinstance(value, (int, float, np.number))
            assert not np.isnan(value)


class TestIntegration:
    def test_full_pipeline(self, sample_prices):
        """Test running all calculations in sequence."""
        df = sample_prices.copy()
        df = calculate_emas(df)
        df = calculate_bollinger_bands(df)
        df = calculate_rsi(df)
        df = calculate_macd(df)
        
        # All columns should be present
        required_cols = ["Close", "EMA_50", "EMA_200", "Upper_BB", "Lower_BB", 
                        "RSI", "MACD", "MACD_Signal", "MACD_Hist"]
        for col in required_cols:
            assert col in df.columns
        
        # No errors and same length
        assert len(df) == len(sample_prices)
