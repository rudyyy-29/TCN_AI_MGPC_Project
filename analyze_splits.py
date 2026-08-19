import numpy as np
from collections import Counter, defaultdict

# ============================================================
# 1. LOAD DATA
# ============================================================

X = np.load("X_gait.npy")
y = np.load("y_gait.npy")
groups = np.load("groups_gait.npy")

train_idx = np.load("train_idx.npy")
val_idx = np.load("val_idx.npy")
test_idx = np.load("test_idx.npy")


# ============================================================
# 2. BASIC INFORMATION
# ============================================================

print("\n========================================")
print("DATASET INFORMATION")
print("========================================")

print("Total windows:", len(X))
print("Total participants:", len(np.unique(groups)))

print("Train windows:", len(train_idx))
print("Validation windows:", len(val_idx))
print("Test windows:", len(test_idx))


# ============================================================
# 3. PARTICIPANTS IN EACH SPLIT
# ============================================================

train_participants = np.unique(groups[train_idx])
val_participants = np.unique(groups[val_idx])
test_participants = np.unique(groups[test_idx])

print("\n========================================")
print("PARTICIPANTS")
print("========================================")

print("Training participants:")
print(train_participants)

print("\nValidation participants:")
print(val_participants)

print("\nTest participants:")
print(test_participants)

print("\nNumber of participants:")
print("Train:", len(train_participants))
print("Validation:", len(val_participants))
print("Test:", len(test_participants))


# ============================================================
# 4. LEAKAGE CHECK
# ============================================================

train_set = set(train_participants)
val_set = set(val_participants)
test_set = set(test_participants)

print("\n========================================")
print("LEAKAGE CHECK")
print("========================================")

print("Train ∩ Validation:", train_set & val_set)
print("Train ∩ Test:", train_set & test_set)
print("Validation ∩ Test:", val_set & test_set)


# ============================================================
# 5. CLASS DISTRIBUTION
# ============================================================

class_names = {
    0: "ITW",
    1: "CP",
    2: "TD"
}

print("\n========================================")
print("CLASS DISTRIBUTION")
print("========================================")

for split_name, indices in [
    ("TRAIN", train_idx),
    ("VALIDATION", val_idx),
    ("TEST", test_idx)
]:

    print(f"\n{split_name}")

    labels = y[indices]
    counts = Counter(labels)

    total = len(labels)

    for class_id in sorted(class_names):

        count = counts[class_id]
        percentage = 100 * count / total

        print(
            f"{class_names[class_id]:>4}: "
            f"{count:4d} windows "
            f"({percentage:6.2f}%)"
        )


# ============================================================
# 6. PARTICIPANT-WISE CLASS DISTRIBUTION
# ============================================================

print("\n========================================")
print("PARTICIPANT-WISE CLASS DISTRIBUTION")
print("========================================")

for split_name, indices in [
    ("TRAIN", train_idx),
    ("VALIDATION", val_idx),
    ("TEST", test_idx)
]:

    print(f"\n--------------- {split_name} ---------------")

    split_groups = groups[indices]
    split_labels = y[indices]

    participants = np.unique(split_groups)

    for participant in participants:

        participant_labels = split_labels[
            split_groups == participant
        ]

        counts = Counter(participant_labels)

        itw = counts[0]
        cp = counts[1]
        td = counts[2]

        print(
            f"Participant {participant}: "
            f"ITW={itw:3d}, "
            f"CP={cp:3d}, "
            f"TD={td:3d}, "
            f"Total={len(participant_labels):3d}"
        )


# ============================================================
# 7. CLASSES PRESENT IN EACH PARTICIPANT
# ============================================================

print("\n========================================")
print("CLASS COVERAGE PER PARTICIPANT")
print("========================================")

for participant in np.unique(groups):

    participant_labels = y[groups == participant]

    present_classes = sorted(np.unique(participant_labels))

    class_names_present = [
        class_names[c]
        for c in present_classes
    ]

    print(
        f"Participant {participant}: "
        f"{class_names_present}"
    )


# ============================================================
# 8. RANDOM BASELINE
# ============================================================

print("\n========================================")
print("BASELINE")
print("========================================")

test_labels = y[test_idx]

class_counts = Counter(test_labels)

majority_class = max(
    class_counts,
    key=class_counts.get
)

majority_accuracy = (
    class_counts[majority_class]
    / len(test_labels)
)

print(
    "Majority class:",
    class_names[majority_class]
)

print(
    "Majority-class accuracy:",
    f"{100 * majority_accuracy:.2f}%"
)


# ============================================================
# DONE
# ============================================================

print("\n========================================")
print("ANALYSIS COMPLETE")
print("========================================")