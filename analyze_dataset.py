import numpy as np

X = np.load("X_gait.npy")
y = np.load("y_gait.npy")
groups = np.load("groups_gait.npy")

train_idx = np.load("train_idx.npy")
val_idx = np.load("val_idx.npy")
test_idx = np.load("test_idx.npy")


print("======================================")
print("DATASET SUMMARY")
print("======================================")

print("X:", X.shape)
print("y:", y.shape)
print("groups:", groups.shape)

print("\nParticipants:", len(np.unique(groups)))


# ======================================
# PARTICIPANTS IN EACH SPLIT
# ======================================

print("\n======================================")
print("PARTICIPANTS")
print("======================================")

print(
    "Train:",
    np.unique(groups[train_idx])
)

print(
    "\nValidation:",
    np.unique(groups[val_idx])
)

print(
    "\nTest:",
    np.unique(groups[test_idx])
)


# ======================================
# WINDOWS PER PARTICIPANT
# ======================================

print("\n======================================")
print("WINDOWS PER PARTICIPANT")
print("======================================")

for participant in np.unique(groups):

    count = np.sum(groups == participant)

    print(
        participant,
        "->",
        count,
        "windows"
    )


# ======================================
# CLASS DISTRIBUTION
# ======================================

print("\n======================================")
print("CLASS DISTRIBUTION")
print("======================================")

class_names = {
    0: "ITW",
    1: "CP",
    2: "TD"
}

for c in [0, 1, 2]:

    print(
        class_names[c],
        "total:",
        np.sum(y == c)
    )

    print(
        "  Train:",
        np.sum(y[train_idx] == c)
    )

    print(
        "  Val  :",
        np.sum(y[val_idx] == c)
    )

    print(
        "  Test :",
        np.sum(y[test_idx] == c)
    )


# ======================================
# BASIC FEATURE STATISTICS
# ======================================

print("\n======================================")
print("FEATURE STATISTICS")
print("======================================")

for feature in range(X.shape[2]):

    values = X[:, :, feature]

    print(
        f"Feature {feature:02d}: "
        f"mean={values.mean():.4f}, "
        f"std={values.std():.4f}, "
        f"min={values.min():.4f}, "
        f"max={values.max():.4f}"
    )


print("\nDONE!")