import csv
import numpy as np

# ============================================================
# Delsys CSV quality check
# ============================================================

FILE = "P01-240109-T2-GAIT-EMG-DELSYS-01.csv"

print("=" * 70)
print("DELSYS CSV QUALITY CHECK")
print("=" * 70)

# ------------------------------------------------------------
# Read CSV
# ------------------------------------------------------------

with open(
    FILE,
    "r",
    encoding="utf-8",
    errors="replace"
) as f:

    rows = list(
        csv.reader(
            f,
            delimiter=";"
        )
    )

print()
print("Total CSV rows:", len(rows))

# ------------------------------------------------------------
# Header information
# ------------------------------------------------------------

print()
print("=" * 70)
print("HEADER")
print("=" * 70)

for i in range(min(6, len(rows))):

    print()
    print(f"Row {i}:")
    print(rows[i][:10])

# ------------------------------------------------------------
# Data starts after row 5
# ------------------------------------------------------------

data_rows = rows[6:]

print()
print("Data rows:", len(data_rows))

# ------------------------------------------------------------
# Convert numeric values
# ------------------------------------------------------------

data = []

for row in data_rows:

    values = []

    for value in row:

        value = value.strip()

        if value == "":
            values.append(np.nan)

        else:

            try:
                value = value.replace(",", ".")
                values.append(float(value))

            except ValueError:
                values.append(np.nan)

    data.append(values)

data = np.array(data, dtype=float)

print()
print("Data shape:", data.shape)

# ------------------------------------------------------------
# Expected 28 channels
# ------------------------------------------------------------

if data.shape[1] != 28:

    print()
    print("WARNING:")
    print(
        "Expected 28 channels, "
        f"but found {data.shape[1]}"
    )

# ------------------------------------------------------------
# NaN analysis
# ------------------------------------------------------------

print()
print("=" * 70)
print("MISSING VALUES")
print("=" * 70)

nan_total = np.isnan(data).sum()

print()
print("Total NaN values:", nan_total)

if nan_total > 0:

    for i in range(data.shape[1]):

        count = np.isnan(data[:, i]).sum()

        if count > 0:

            print(
                f"Feature {i:02d}: "
                f"{count} NaN values"
            )

else:

    print("No NaN values found.")

# ------------------------------------------------------------
# Zero analysis
# ------------------------------------------------------------

print()
print("=" * 70)
print("ZERO VALUES")
print("=" * 70)

for i in range(data.shape[1]):

    zero_count = np.sum(
        data[:, i] == 0
    )

    percentage = (
        100 * zero_count / len(data)
    )

    print(
        f"Feature {i:02d}: "
        f"{zero_count:8d} zeros "
        f"({percentage:6.2f}%)"
    )

# ------------------------------------------------------------
# Rows containing zeros
# ------------------------------------------------------------

all_zero_rows = np.all(
    data == 0,
    axis=1
)

partial_zero_rows = (
    np.any(data == 0, axis=1)
    &
    ~all_zero_rows
)

print()
print("=" * 70)
print("ZERO ROW ANALYSIS")
print("=" * 70)

print()
print(
    "Completely zero rows:",
    np.sum(all_zero_rows)
)

print(
    "Rows containing at least one zero:",
    np.sum(partial_zero_rows)
)

# ------------------------------------------------------------
# Complete sensor zero blocks
# ------------------------------------------------------------

print()
print("=" * 70)
print("SENSOR ZERO BLOCKS")
print("=" * 70)

sensor_names = [
    "TA Left",
    "TA Right",
    "GM Left",
    "GM Right"
]

for sensor_index, sensor_name in enumerate(
    sensor_names
):

    start = sensor_index * 7
    end = start + 7

    sensor_data = data[:, start:end]

    zero_rows = np.all(
        sensor_data == 0,
        axis=1
    )

    count = np.sum(zero_rows)

    percentage = (
        100 * count / len(data)
    )

    print(
        f"{sensor_name:10s}: "
        f"{count:8d} rows "
        f"({percentage:6.2f}%)"
    )

# ------------------------------------------------------------
# Feature ranges
# ------------------------------------------------------------

print()
print("=" * 70)
print("FEATURE RANGES")
print("=" * 70)

feature_names = [
    "TA Left EMG",
    "TA Left ACC X",
    "TA Left ACC Y",
    "TA Left ACC Z",
    "TA Left GYRO X",
    "TA Left GYRO Y",
    "TA Left GYRO Z",

    "TA Right EMG",
    "TA Right ACC X",
    "TA Right ACC Y",
    "TA Right ACC Z",
    "TA Right GYRO X",
    "TA Right GYRO Y",
    "TA Right GYRO Z",

    "GM Left EMG",
    "GM Left ACC X",
    "GM Left ACC Y",
    "GM Left ACC Z",
    "GM Left GYRO X",
    "GM Left GYRO Y",
    "GM Left GYRO Z",

    "GM Right EMG",
    "GM Right ACC X",
    "GM Right ACC Y",
    "GM Right ACC Z",
    "GM Right GYRO X",
    "GM Right GYRO Y",
    "GM Right GYRO Z"
]

print()

for i in range(
    min(28, data.shape[1])
):

    valid = data[:, i][
        ~np.isnan(data[:, i])
    ]

    print(
        f"{i:02d} "
        f"{feature_names[i]:20s} "
        f"min={np.min(valid):10.3f} "
        f"max={np.max(valid):10.3f} "
        f"mean={np.mean(valid):10.3f} "
        f"std={np.std(valid):10.3f}"
    )

# ------------------------------------------------------------
# Finish
# ------------------------------------------------------------

print()
print("=" * 70)
print("QUALITY CHECK COMPLETE")
print("=" * 70)