import pandas as pd
import numpy as np
import os

# folder path
data_folder = r"C:\Users\matsi\OneDrive\Desktop\313540017_hw1\dataset"

# input and output files
input_file = os.path.join(data_folder, "BTCUSDT_1m_2026_01_02_merged.csv")
output_file = os.path.join(data_folder, "BTCUSDT_final_ml_dataset.csv")

# load merged file
df = pd.read_csv(input_file)

# parse time
df["open_time"] = pd.to_datetime(df["open_time"])
df["close_time"] = pd.to_datetime(df["close_time"])

# sort by time
df = df.sort_values("open_time").reset_index(drop=True)

# numeric conversion
numeric_cols = [
    "open", "high", "low", "close", "volume",
    "quote_asset_volume", "num_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ---------- features ----------

# returns
df["return_1m"] = df["close"].pct_change(1)
df["return_3m"] = df["close"].pct_change(3)
df["return_5m"] = df["close"].pct_change(5)

# rolling volatility
df["volatility_5m"] = df["return_1m"].rolling(window=5).std()

# MACD
ema_12 = df["close"].ewm(span=12, adjust=False).mean()
ema_26 = df["close"].ewm(span=26, adjust=False).mean()
df["macd"] = ema_12 - ema_26
df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
df["macd_hist"] = df["macd"] - df["macd_signal"]

# OBV
df["obv"] = 0.0
for i in range(1, len(df)):
    if df.loc[i, "close"] > df.loc[i - 1, "close"]:
        df.loc[i, "obv"] = df.loc[i - 1, "obv"] + df.loc[i, "volume"]
    elif df.loc[i, "close"] < df.loc[i - 1, "close"]:
        df.loc[i, "obv"] = df.loc[i - 1, "obv"] - df.loc[i, "volume"]
    else:
        df.loc[i, "obv"] = df.loc[i - 1, "obv"]

# ADX
df["prev_close"] = df["close"].shift(1)
df["high_diff"] = df["high"] - df["high"].shift(1)
df["low_diff"] = df["low"].shift(1) - df["low"]

df["+dm"] = np.where((df["high_diff"] > df["low_diff"]) & (df["high_diff"] > 0), df["high_diff"], 0.0)
df["-dm"] = np.where((df["low_diff"] > df["high_diff"]) & (df["low_diff"] > 0), df["low_diff"], 0.0)

tr1 = df["high"] - df["low"]
tr2 = (df["high"] - df["prev_close"]).abs()
tr3 = (df["low"] - df["prev_close"]).abs()
df["tr"] = np.maximum(tr1, np.maximum(tr2, tr3))

window = 14
df["tr_smooth"] = df["tr"].rolling(window=window).mean()
df["+dm_smooth"] = df["+dm"].rolling(window=window).mean()
df["-dm_smooth"] = df["-dm"].rolling(window=window).mean()

df["+di"] = 100 * (df["+dm_smooth"] / df["tr_smooth"])
df["-di"] = 100 * (df["-dm_smooth"] / df["tr_smooth"])

df["dx"] = 100 * (abs(df["+di"] - df["-di"]) / (df["+di"] + df["-di"]))
df["adx"] = df["dx"].rolling(window=window).mean()

# ---------- label ----------
df["future_close_5m"] = df["close"].shift(-5)
df["label"] = np.where(df["future_close_5m"] > df["close"], 1, 0)

# drop helper columns
drop_cols = [
    "ignore", "prev_close", "high_diff", "low_diff",
    "+dm", "-dm", "tr", "tr_smooth", "+dm_smooth",
    "-dm_smooth", "+di", "-di", "dx", "future_close_5m"
]
df = df.drop(columns=drop_cols, errors="ignore")

# drop NaN rows caused by rolling and shifting
df = df.dropna().reset_index(drop=True)

# save final ML dataset
df.to_csv(output_file, index=False)

print("Saved final ML dataset to:", output_file)
print("Shape:", df.shape)
print(df.head())
print(df["label"].value_counts())