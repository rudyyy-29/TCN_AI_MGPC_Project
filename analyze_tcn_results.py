import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# LOAD DATA
# ============================================================

X = np.load("X_gait.npy")
y = np.load("y_gait.npy")
groups = np.load("groups_gait.npy")

test_idx = np.load("test_idx.npy")

print("========================================")
print("TCN TEST DATA ANALYSIS")
print("========================================")

print("Total dataset:", len(X))
print("Test samples :", len(test_idx))


# ============================================================
# TEST PARTICIPANTS
# ============================================================

test_groups = groups[test_idx]

print("\n========================================")
print("TEST PARTICIPANTS")
print("========================================")

unique_groups = np.unique(test_groups)

for participant in unique_groups:

    mask = test_groups == participant

    participant_labels = y[test_idx][mask]

    print(
        participant,
        "->",
        len(participant_labels),
        "windows"
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\n========================================")
print("TEST CLASS DISTRIBUTION")
print("========================================")

for c in np.unique(y):

    count = np.sum(
        y[test_idx] == c
    )

    print(
        f"Class {c}: {count}"
    )


# ============================================================
# BASELINE
# ============================================================

print("\n========================================")
print("BASELINE")
print("========================================")

values, counts = np.unique(
    y[test_idx],
    return_counts=True
)

majority_class = values[np.argmax(counts)]

baseline_accuracy = np.mean(
    y[test_idx] == majority_class
)

print("Majority class:", majority_class)
print(
    f"Baseline accuracy: "
    f"{baseline_accuracy * 100:.2f}%"
)


print("\nAnalysis complete.")