import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# --- 1. CONFIGURATION & DATA FETCHING ---
end_date = datetime.now()
start_date = end_date - timedelta(days=3 * 365)  # 3 Year lookback

print("Fetching data from Yahoo Finance...")
# Fetch Bitcoin and IBIT data
btc = yf.download("BTC-USD", start=start_date, end=end_date)["Close"]
ibit = yf.download("IBIT", start=start_date, end=end_date)["Close"]

# If yfinance returns a DataFrame (happens with single columns in newer versions), convert to Series
if isinstance(btc, pd.DataFrame):
    btc = btc.squeeze()
if isinstance(ibit, pd.DataFrame):
    ibit = ibit.squeeze()

# Combine into a single DataFrame to align dates for correlation
df_combined = pd.DataFrame({"BTC": btc, "IBIT": ibit})

# Calculate correlation only on the days where both existed (Drop NaNs)
correlation = df_combined.dropna().corr().iloc[0, 1]
print(f"Correlation between BTC and IBIT (Since IBIT inception): {correlation:.4f}")

# For the technical analysis, we will use the full 3-year BTC dataset
df = pd.DataFrame({"Close": btc})

# --- 2. TECHNICAL INDICATOR CALCULATIONS ---
print("Calculating technical indicators...")

# EMAs (50-day and 200-day)
df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
df["EMA_200"] = df["Close"].ewm(span=200, adjust=False).mean()

# Bollinger Bands (20-day SMA, 2 Standard Deviations)
df["SMA_20"] = df["Close"].rolling(window=20).mean()
df["STD_20"] = df["Close"].rolling(window=20).std()
df["Upper_BB"] = df["SMA_20"] + (df["STD_20"] * 2)
df["Lower_BB"] = df["SMA_20"] - (df["STD_20"] * 2)

# RSI (14-day)
delta = df["Close"].diff()
gain = delta.where(delta > 0, 0)
loss = -delta.where(delta < 0, 0)
avg_gain = gain.rolling(window=14, min_periods=1).mean()
avg_loss = loss.rolling(window=14, min_periods=1).mean()
rs = avg_gain / avg_loss
df["RSI"] = 100 - (100 / (1 + rs))

# MACD (12-day EMA - 26-day EMA), Signal (9-day EMA of MACD)
ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
df["MACD"] = ema_12 - ema_26
df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

# --- 3. PLOTTING THE DATA ---
print("Generating charts...")
plt.style.use("dark_background")  # Better for financial charts
fig, (ax1, ax2, ax3) = plt.subplots(
    3, 1, figsize=(16, 12), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]}
)

# Top Chart: Price, EMAs, and Bollinger Bands
ax1.plot(df.index, df["Close"], label="BTC-USD Price", color="white", linewidth=1.5)
ax1.plot(df.index, df["EMA_50"], label="50-Day EMA", color="cyan", alpha=0.7)
ax1.plot(
    df.index,
    df["EMA_200"],
    label="200-Day EMA (Institutional Trend)",
    color="magenta",
    linewidth=2,
)
ax1.plot(
    df.index,
    df["Upper_BB"],
    label="Upper Bollinger Band",
    color="gray",
    linestyle="--",
    alpha=0.5,
)
ax1.plot(
    df.index,
    df["Lower_BB"],
    label="Lower Bollinger Band",
    color="gray",
    linestyle="--",
    alpha=0.5,
)
ax1.fill_between(df.index, df["Lower_BB"], df["Upper_BB"], color="gray", alpha=0.1)
ax1.set_title("Bitcoin (BTC-USD) 3-Year Technical Analysis", fontsize=16)
ax1.set_ylabel("Price (USD)")
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.2)

# Middle Chart: RSI
ax2.plot(df.index, df["RSI"], color="yellow", label="RSI (14)")
ax2.axhline(70, color="red", linestyle="--", alpha=0.5, label="Overbought (70)")
ax2.axhline(30, color="green", linestyle="--", alpha=0.5, label="Oversold (30)")
ax2.fill_between(df.index, 30, 70, color="yellow", alpha=0.05)
ax2.set_ylabel("RSI")
ax2.set_ylim(0, 100)
ax2.legend(loc="upper left")
ax2.grid(True, alpha=0.2)

# Bottom Chart: MACD
ax3.plot(df.index, df["MACD"], color="cyan", label="MACD Line")
ax3.plot(df.index, df["MACD_Signal"], color="orange", label="Signal Line")
# Color the histogram based on positive/negative
colors = ["green" if val > 0 else "red" for val in df["MACD_Hist"]]
ax3.bar(df.index, df["MACD_Hist"], color=colors, alpha=0.5, label="MACD Histogram")
ax3.set_ylabel("MACD")
ax3.set_xlabel("Date")
ax3.legend(loc="upper left")
ax3.grid(True, alpha=0.2)

# Display the final printout for today
print("\n--- CURRENT METRICS (LATEST CLOSE) ---")
print(f"BTC Price: ${df['Close'].iloc[-1]:,.2f}")
print(f"200-Day EMA: ${df['EMA_200'].iloc[-1]:,.2f}")
print(f"RSI: {df['RSI'].iloc[-1]:.2f} (Below 30 is oversold)")
print(f"Lower Bollinger Band: ${df['Lower_BB'].iloc[-1]:,.2f}")

plt.tight_layout()
plt.show()
