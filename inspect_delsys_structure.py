import csv
import numpy as np

FILE = "P01-240109-T2-GAIT-EMG-DELSYS-01.csv"

print("=" * 70)
print("DELSYS DATA STRUCTURE INSPECTION")
print("=" * 70)

# ============================================================
# LOAD CSV
# ============================================================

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
print("Total rows:", len(rows))

# ============================================================
# SHOW SELECTED ROWS
# ============================================================

print()
print("=" * 70)
print("SELECTED CSV ROWS")
print("=" * 70)

indices = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    20,
    50,
    100,
    1000,
    5000,
    10000,
    20000,
    30000,
    33000,
    33230,
    33235
]

for i in indices:

    if i < len(rows):

        print()
        print(f"ROW {i}")

        print(
            rows[i][:10]
        )

# ============================================================
# CONVERT DATA
# ============================================================

data_rows = rows[6:]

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

                values.append(
                    float(value)
                )

            except ValueError:

                values.append(np.nan)

    data.append(values)

data = np.array(
    data,
    dtype=float
)

print()
print("=" * 70)
print("DATA ARRAY")
print("=" * 70)

print()
print("Shape:", data.shape)

# ============================================================
# ROW VALIDITY
# ============================================================

valid_counts = np.sum(
    ~np.isnan(data),
    axis=1
)

print()
print("=" * 70)
print("VALID VALUES PER ROW")
print("=" * 70)

unique_counts, frequencies = np.unique(
    valid_counts,
    return_counts=True
)

for count, frequency in zip(
    unique_counts,
    frequencies
):

    print(
        f"{int(count):2d} valid values: "
        f"{int(frequency):6d} rows"
    )

# ============================================================
# FIRST FULLY VALID ROW
# ============================================================

fully_valid = (
    valid_counts == data.shape[1]
)

valid_indices = np.where(
    fully_valid
)[0]

print()
print("=" * 70)
print("FULLY VALID ROWS")
print("=" * 70)

print()

if len(valid_indices) > 0:

    print(
        "First fully valid row:",
        valid_indices[0]
    )

    print(
        "Last fully valid row:",
        valid_indices[-1]
    )

    print(
        "Number of fully valid rows:",
        len(valid_indices)
    )

else:

    print(
        "No completely valid rows found."
    )

# ============================================================
# VALID DATA BY COLUMN
# ============================================================

print()
print("=" * 70)
print("VALID DATA BY FEATURE")
print("=" * 70)

for i in range(
    data.shape[1]
):

    valid = ~np.isnan(
        data[:, i]
    )

    if np.any(valid):

        first = np.where(valid)[0][0]
        last = np.where(valid)[0][-1]

        count = np.sum(valid)

        print(
            f"Feature {i:02d}: "
            f"valid={count:6d}, "
            f"first={first:6d}, "
            f"last={last:6d}"
        )

    else:

        print(
            f"Feature {i:02d}: NO VALID DATA"
        )

# ============================================================
# CONTIGUOUS VALID BLOCKS
# ============================================================

print()
print("=" * 70)
print("VALID DATA BLOCKS")
print("=" * 70)

for feature in [0, 1, 7, 8, 14, 15, 21, 22]:

    valid = ~np.isnan(
        data[:, feature]
    )

    changes = np.diff(
        valid.astype(int)
    )

    starts = np.where(
        changes == 1
    )[0] + 1

    ends = np.where(
        changes == -1
    )[0]

    if valid[0]:
        starts = np.r_[0, starts]

    if valid[-1]:
        ends = np.r_[
            ends,
            len(valid) - 1
        ]

    print()
    print(
        f"Feature {feature:02d}"
    )

    for start, end in zip(
        starts,
        ends
    ):

        print(
            f"  Valid block: "
            f"{start} -> {end} "
            f"({end-start+1} rows)"
        )

# ============================================================
# CHECK FIRST VALID BLOCK VALUES
# ============================================================

print()
print("=" * 70)
print("FIRST VALID SENSOR DATA")
print("=" * 70)

for i in range(
    len(data)
):

    if np.all(
        ~np.isnan(data[i])
    ):

        print()
        print(
            "First complete row index:",
            i
        )

        print(
            data[i]
        )

        break

# ============================================================
# CHECK LAST VALID BLOCK VALUES
# ============================================================

print()
print("=" * 70)
print("LAST VALID SENSOR DATA")
print("=" * 70)

for i in range(
    len(data) - 1,
    -1,
    -1
):

    if np.all(
        ~np.isnan(data[i])
    ):

        print()
        print(
            "Last complete row index:",
            i
        )

        print(
            data[i]
        )

        break

# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("STRUCTURE INSPECTION COMPLETE")
print("=" * 70)