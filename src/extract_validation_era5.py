
from pathlib import Path
from getpass import getpass
import time

import pandas as pd
import numpy as np
import xarray as xr


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"
BATCH_DIR = OUTPUT_DIR / "validation_era5_batches"

INPUT_FILE = OUTPUT_DIR / "validation_negative_points.csv"

BATCH_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. EXTRACTION SETTINGS
# ==========================================

ERA5_VARS = [
    "u10",
    "v10",
    "t2m",
    "d2m",
    "msl",
    "sst"
]

BATCH_SIZE = 10
MAX_RETRIES = 4

WAIT_BETWEEN_RETRIES = 10


# ==========================================
# 3. CHECK INPUT DATA
# ==========================================

print("\n===== VALIDATION ERA5 EXTRACTION =====")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

val_neg = pd.read_csv(INPUT_FILE)

val_neg["ISO_TIME"] = pd.to_datetime(
    val_neg["ISO_TIME"]
)

total = len(val_neg)

print("Validation negative samples:", total)

if total == 0:
    raise ValueError("Validation dataset is empty.")

required_columns = [
    "ISO_TIME",
    "LAT",
    "LON",
    "cyclone_label"
]

missing_columns = [
    col for col in required_columns
    if col not in val_neg.columns
]

if missing_columns:
    raise ValueError(
        f"Missing input columns: {missing_columns}"
    )

if val_neg[required_columns].isnull().any().any():
    raise ValueError("Input contains missing required values.")


# ==========================================
# 4. CONNECT TO ERA5
# ==========================================

print("\nConnecting to ECMWF ERA5...")

cds_key = getpass("Enter your CDS API key: ")

ERA5_URL = (
    "https://arco.datastores.ecmwf.int/"
    "cadl-arco-geo-002/arco/"
    "reanalysis_era5_single_levels/sfc/"
    "geoChunked.zarr"
)

era5_geo = xr.open_zarr(
    ERA5_URL,
    consolidated=True,
    storage_options={
        "headers": {
            "Authorization": f"Bearer {cds_key}"
        }
    }
)

available_variables = list(era5_geo.data_vars)

missing_variables = [
    var for var in ERA5_VARS
    if var not in available_variables
]

if missing_variables:
    raise ValueError(
        f"ERA5 variables unavailable: {missing_variables}"
    )

print("ERA5 connected successfully!")
print("Required variables verified:", ERA5_VARS)


# ==========================================
# 5. BATCH EXTRACTION FUNCTION
# ==========================================

def extract_one_batch(batch):

    time_indexer = xr.DataArray(
        batch["ISO_TIME"].to_numpy(),
        dims="points"
    )

    lat_indexer = xr.DataArray(
        batch["LAT"].to_numpy(),
        dims="points"
    )

    lon_indexer = xr.DataArray(
        batch["LON"].to_numpy(),
        dims="points"
    )

    selected = era5_geo[ERA5_VARS].sel(
        time=time_indexer,
        latitude=lat_indexer,
        longitude=lon_indexer,
        method="nearest"
    )

    # Download all variables together
    selected.load()

    result = batch[
        ["ISO_TIME", "LAT", "LON", "cyclone_label"]
    ].copy()

    for var in ERA5_VARS:
        result[var] = selected[var].values

    return result


# ==========================================
# 6. EXTRACT AND SAVE BATCHES
# ==========================================

number_of_batches = (
    total + BATCH_SIZE - 1
) // BATCH_SIZE

print("\nTotal batches:", number_of_batches)
print("Batch size:", BATCH_SIZE)

failed_batches = []

for batch_num, start in enumerate(
    range(0, total, BATCH_SIZE),
    start=1
):

    end = min(start + BATCH_SIZE, total)

    output_file = (
        BATCH_DIR /
        f"val_neg_batch_{batch_num:03d}.csv"
    )

    # Resume support
    if output_file.exists():

        try:
            existing = pd.read_csv(output_file)

            if (
                len(existing) == end - start
                and all(var in existing.columns for var in ERA5_VARS)
            ):
                print(
                    f"\nBatch {batch_num}/{number_of_batches} "
                    "already completed. Skipping."
                )
                continue

        except Exception:
            pass

        print("Existing batch incomplete. Re-extracting.")
        output_file.unlink()

    batch = val_neg.iloc[start:end].copy()

    print(
        f"\n===== BATCH {batch_num}/{number_of_batches} ====="
    )

    print(f"Rows: {start} to {end - 1}")

    success = False

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            result = extract_one_batch(batch)

            if len(result) != len(batch):
                raise ValueError(
                    "Extracted row count does not match input."
                )

            # Save immediately
            result.to_csv(
                output_file,
                index=False
            )

            print("Batch saved:", output_file.name)
            print("Rows extracted:", len(result))

            success = True
            break

        except Exception as e:

            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed."
            )

            print(
                f"Error: {type(e).__name__}: {e}"
            )

            if attempt < MAX_RETRIES:

                wait_time = (
                    WAIT_BETWEEN_RETRIES * attempt
                )

                print(
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

    if not success:

        failed_batches.append(batch_num)

        print(
            f"Batch {batch_num} failed after all retries."
        )

        print(
            "Stopping extraction to avoid incomplete data."
        )

        break


# ==========================================
# 7. CHECK EXTRACTION COMPLETENESS
# ==========================================

print("\n===== EXTRACTION STATUS =====")

all_files = []

for batch_num, start in enumerate(
    range(0, total, BATCH_SIZE),
    start=1
):

    end = min(start + BATCH_SIZE, total)

    output_file = (
        BATCH_DIR /
        f"val_neg_batch_{batch_num:03d}.csv"
    )

    if not output_file.exists():
        failed_batches.append(batch_num)
        continue

    try:

        check_df = pd.read_csv(output_file)

        valid = (
            len(check_df) == end - start
            and all(var in check_df.columns for var in ERA5_VARS)
        )

        if valid:
            all_files.append(output_file)
        else:
            failed_batches.append(batch_num)

    except Exception:
        failed_batches.append(batch_num)


failed_batches = sorted(set(failed_batches))

if failed_batches:

    print("Extraction incomplete.")
    print("Missing or invalid batches:", failed_batches)

    print(
        "Run the script again to resume missing batches."
    )

    raise RuntimeError(
        "Not all validation ERA5 batches are complete."
    )


# ==========================================
# 8. MERGE ALL BATCHES
# ==========================================

print("\nMerging all validation batches...")

val_neg_era5 = pd.concat(
    [
        pd.read_csv(file)
        for file in all_files
    ],
    ignore_index=True
)

# Check final row count
if len(val_neg_era5) != total:
    raise ValueError(
        f"Expected {total} rows, got {len(val_neg_era5)}"
    )

# Check missing ERA5 values
print("\n===== MISSING VALUE ANALYSIS =====")

missing_report = pd.DataFrame({
    "Missing Values": val_neg_era5[ERA5_VARS].isnull().sum(),
    "Missing Percentage": (
        val_neg_era5[ERA5_VARS].isnull().mean() * 100
    ).round(2)
})

print(missing_report)


# ==========================================
# 9. SAVE FINAL DATASET
# ==========================================

FINAL_FILE = OUTPUT_DIR / "validation_negative_era5.csv"

val_neg_era5.to_csv(
    FINAL_FILE,
    index=False
)

print("\n===== FINAL RESULTS =====")

print("Expected samples:", total)
print("Extracted samples:", len(val_neg_era5))
print("ERA5 variables:", ERA5_VARS)

print("Final file:", FINAL_FILE)

print("\nVALIDATION ERA5 EXTRACTION COMPLETED!")
