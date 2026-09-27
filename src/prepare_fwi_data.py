from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

files = list(RAW_DIR.glob("ara2_*.csv"))

if not files:
    raise FileNotFoundError("No ara2_*.csv files found in data/raw")

all_data = []

for file in files:
    df = pd.read_csv(file)

    df["pond_id"] = file.stem

    all_data.append(df)

data = pd.concat(all_data, ignore_index=True)

print("\nFiles loaded:", len(files))
print("Total rows:", len(data))
print("\nColumns:")
print(data.columns.tolist())

print("\nFirst 5 rows:")
print(data.head())

print("\nMissing values:")
print(data.isna().sum())

required_columns = [
    "Date/Time (IST)",
    "DO (mg/L)",
    "pH",
    "Temperature (°C)"
]

missing_columns = [
    col for col in required_columns
    if col not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

    data["Date/Time (IST)"] = pd.to_datetime(
    data["Date/Time (IST)"],
    errors="coerce"
)
for col in [
    "DO (mg/L)",
    "pH",
    "Temperature (°C)"
]:
    data[col] = pd.to_numeric(
        data[col],
        errors="coerce"
    )

before = len(data)

data = data.dropna(
    subset=[
        "Date/Time (IST)",
        "DO (mg/L)",
        "pH",
        "Temperature (°C)"
    ]
)

data = data[
    (data["DO (mg/L)"] != 0) &
    (data["pH"] != 0) &
    (data["Temperature (°C)"] != 0)
]

after = len(data)

print("\nRows before cleaning:", before)
print("Rows after cleaning:", after)
print("Rows removed:", before - after)
data = data.sort_values(
    ["pond_id", "Date/Time (IST)"]
).reset_index(drop=True)

output_file = PROCESSED_DIR / "fwi_continuous_clean.csv"

data.to_csv(
    output_file,
    index=False
)

print("\nClean dataset saved to:")
print(output_file)

print("\nFinal dataset shape:")
print(data.shape)

print("\nData by pond:")
print(data["pond_id"].value_counts())

print("\nFinal preview:")
print(data.head(10))