import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

# ==========================================
# LOAD DATA
# ==========================================

X = np.load("X_gait.npy")
y = np.load("y_gait.npy")
groups = np.load("groups_gait.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)
print("groups shape:", groups.shape)
print("Unique participants:", len(np.unique(groups)))

# ==========================================
# STRATIFIED GROUP SPLIT
# ==========================================

# We want:
# - No participant leakage
# - All classes represented
# - Approximately 70% train
# - Approximately 15% validation
# - Approximately 15% test

sgkf = StratifiedGroupKFold(
    n_splits=7,
    shuffle=True,
    random_state=42
)

folds = list(sgkf.split(X, y, groups))

# Use:
# Fold 0 -> validation
# Fold 1 -> test
# Remaining folds -> training

val_idx = folds[0][1]
test_idx = folds[1][1]

train_idx = np.concatenate([
    folds[i][1] for i in range(2, 7)
])

# ==========================================
# SAVE SPLITS
# ==========================================

np.save("train_idx.npy", train_idx)
np.save("val_idx.npy", val_idx)
np.save("test_idx.npy", test_idx)

# ==========================================
# INFORMATION
# ==========================================

print("\n==============================")
print("PARTICIPANT-WISE STRATIFIED SPLIT")
print("==============================")

print("Training windows:", len(train_idx))
print("Validation windows:", len(val_idx))
print("Testing windows:", len(test_idx))

print("\nParticipants:")
print("Train:", len(np.unique(groups[train_idx])))
print("Validation:", len(np.unique(groups[val_idx])))
print("Test:", len(np.unique(groups[test_idx])))

# ==========================================
# CHECK FOR LEAKAGE
# ==========================================

train_groups = set(groups[train_idx])
val_groups = set(groups[val_idx])
test_groups = set(groups[test_idx])

print("\n==============================")
print("LEAKAGE CHECK")
print("==============================")

print("Train ∩ Validation:", train_groups & val_groups)
print("Train ∩ Test:", train_groups & test_groups)
print("Validation ∩ Test:", val_groups & test_groups)

# ==========================================
# CLASS DISTRIBUTION
# ==========================================

classes = np.unique(y)

print("\n==============================")
print("CLASS DISTRIBUTION")
print("==============================")

for c in classes:

    print(f"\nClass {c}")

    print(" Train:", np.sum(y[train_idx] == c))
    print(" Val  :", np.sum(y[val_idx] == c))
    print(" Test :", np.sum(y[test_idx] == c))

# ==========================================
# CHECK THAT EVERY CLASS EXISTS
# ==========================================

print("\n==============================")
print("CLASS PRESENCE CHECK")
print("==============================")

for c in classes:

    train_count = np.sum(y[train_idx] == c)
    val_count = np.sum(y[val_idx] == c)
    test_count = np.sum(y[test_idx] == c)

    print(
        f"Class {c}: "
        f"Train={train_count}, "
        f"Val={val_count}, "
        f"Test={test_count}"
    )

    if train_count == 0 or val_count == 0 or test_count == 0:
        print("WARNING: Class missing from one split!")

print("\nDone!")