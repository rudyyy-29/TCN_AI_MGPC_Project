import numpy as np

print("=" * 60)
print("FEATURE INSPECTION")
print("=" * 60)

# ============================================================
# LOAD DATA
# ============================================================

X = np.load("X_gait.npy")
y = np.load("y_gait.npy")

print()
print("X shape:", X.shape)
print("y shape:", y.shape)

# ============================================================
# BASIC INFORMATION
# ============================================================

samples = X.shape[0]
time_points = X.shape[1]
features = X.shape[2]

print()
print("Samples     :", samples)
print("Time points :", time_points)
print("Features    :", features)

# ============================================================
# FEATURE STATISTICS
# ============================================================

print()
print("=" * 60)
print("FEATURE STATISTICS")
print("=" * 60)

for i in range(features):

    feature_data = X[:, :, i]

    mean = np.mean(feature_data)
    std = np.std(feature_data)

    minimum = np.min(feature_data)
    maximum = np.max(feature_data)

    median = np.median(feature_data)

    print(
        f"Feature {i:02d} | "
        f"Mean={mean:10.4f} | "
        f"Std={std:10.4f} | "
        f"Min={minimum:10.4f} | "
        f"Max={maximum:10.4f} | "
        f"Median={median:10.4f}"
    )

# ============================================================
# CHECK FOR NaN
# ============================================================

print()
print("=" * 60)
print("DATA QUALITY")
print("=" * 60)

print()

print(
    "NaN values:",
    np.isnan(X).sum()
)

print(
    "Infinite values:",
    np.isinf(X).sum()
)

# ============================================================
# CHECK LABELS
# ============================================================

print()
print("=" * 60)
print("CLASS LABELS")
print("=" * 60)

classes, counts = np.unique(
    y,
    return_counts=True
)

for c, count in zip(classes, counts):

    if c == 0:
        name = "ITW"

    elif c == 1:
        name = "CP"

    elif c == 2:
        name = "TD"

    else:
        name = f"Class {c}"

    print(
        f"{name}: {count} samples"
    )

# ============================================================
# CHECK FOR CONSTANT FEATURES
# ============================================================

print()
print("=" * 60)
print("LOW-VARIANCE FEATURES")
print("=" * 60)

for i in range(features):

    std = np.std(
        X[:, :, i]
    )

    if std < 1e-6:

        print(
            f"Feature {i} appears constant."
        )

# ============================================================
# CORRELATION BETWEEN FEATURES
# ============================================================

print()
print("=" * 60)
print("FEATURE CORRELATION")
print("=" * 60)

# Flatten time dimension so each feature becomes one vector

X_flat = X.reshape(
    samples * time_points,
    features
)

correlation = np.corrcoef(
    X_flat,
    rowvar=False
)

print()
print(
    "Correlation matrix shape:",
    correlation.shape
)

print()
print(
    "Highly correlated feature pairs:"
)

found = 0

for i in range(features):

    for j in range(i + 1, features):

        corr = correlation[i, j]

        if abs(corr) >= 0.95:

            print(
                f"Feature {i:02d} <-> "
                f"Feature {j:02d} : "
                f"correlation = {corr:.4f}"
            )

            found += 1

if found == 0:

    print(
        "No feature pairs with "
        "|correlation| >= 0.95"
    )

# ============================================================
# CLASS-WISE FEATURE MEANS
# ============================================================

print()
print("=" * 60)
print("CLASS-WISE FEATURE MEANS")
print("=" * 60)

for c in classes:

    class_data = X[
        y == c
    ]

    class_mean = np.mean(
        class_data,
        axis=(0, 1)
    )

    if c == 0:
        name = "ITW"

    elif c == 1:
        name = "CP"

    elif c == 2:
        name = "TD"

    else:
        name = f"Class {c}"

    print()
    print(name)

    for i in range(features):

        print(
            f"Feature {i:02d}: "
            f"{class_mean[i]:.6f}"
        )

# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 60)
print("FEATURE INSPECTION COMPLETE")
print("=" * 60)