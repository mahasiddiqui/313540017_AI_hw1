import pandas as pd
import os

# change this to your folder path
data_folder = r"C:\Users\matsi\OneDrive\Desktop\313540017_hw1\dataset"
csv_files = [
    "BTCUSDT-1m-2026-01.csv",
    "BTCUSDT-1m-2026-02.csv"
]

columns = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "num_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore"
]

all_dfs = []

for file_name in csv_files:
    file_path = os.path.join(data_folder, file_name)
    df = pd.read_csv(file_path, header=None)
    df.columns = columns
    all_dfs.append(df)

# combine the months
merged_df = pd.concat(all_dfs, ignore_index=True)

# convert timestamps
merged_df["open_time"] = pd.to_datetime(merged_df["open_time"], unit="us")
merged_df["close_time"] = pd.to_datetime(merged_df["close_time"], unit="us")

# sort by time
merged_df = merged_df.sort_values("open_time").reset_index(drop=True)

# remove duplicate timestamps
merged_df = merged_df.drop_duplicates(subset=["open_time"])

# convert numeric columns
numeric_cols = [
    "open", "high", "low", "close", "volume",
    "quote_asset_volume", "num_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume"
]

for col in numeric_cols:
    merged_df[col] = pd.to_numeric(merged_df[col], errors="coerce")

# save merged dataset
output_file = os.path.join(data_folder, "BTCUSDT_1m_2026_01_02_merged.csv")
merged_df.to_csv(output_file, index=False)

print("Saved:", output_file)
print("Shape:", merged_df.shape)
print(merged_df.head())
print(merged_df.tail())