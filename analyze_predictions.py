# ============================================================
# analyze_predictions.py
# ============================================================
# Detailed analysis of TCN predictions
#
# This script:
#   1. Loads saved TCN predictions
#   2. Loads actual test labels
#   3. Calculates overall metrics
#   4. Calculates per-class metrics
#   5. Displays confusion matrix
#   6. Calculates per-participant performance
#   7. Shows which participants are difficult
#   8. Shows prediction distribution
#   9. Saves analysis results
# ============================================================

import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

# ============================================================
# SETTINGS
# ============================================================

PREDICTIONS_FILE = "tcn_test_predictions.npy"
ACTUAL_FILE = "tcn_test_actual.npy"

TEST_INDEX_FILE = "test_idx.npy"
GROUPS_FILE = "groups_gait.npy"

# Original dataset files
X_FILE = "X_gait.npy"
Y_FILE = "y_gait.npy"

CLASS_NAMES = {
    0: "ITW",
    1: "CP",
    2: "TD"
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def class_name(label):

    label = int(label)

    return CLASS_NAMES.get(
        label,
        f"Class_{label}"
    )


def print_separator():

    print("=" * 70)


def safe_divide(a, b):

    if b == 0:
        return 0.0

    return a / b


# ============================================================
# HEADER
# ============================================================

print_separator()
print("TCN PREDICTION ANALYSIS")
print_separator()


# ============================================================
# CHECK FILES
# ============================================================

print()
print("Checking required files...")
print()

required_files = [
    PREDICTIONS_FILE,
    ACTUAL_FILE
]

for file in required_files:

    if os.path.exists(file):

        print(f"[OK] {file}")

    else:

        print(f"[ERROR] Missing file: {file}")

        raise FileNotFoundError(
            f"Required file '{file}' was not found."
        )


# ============================================================
# LOAD PREDICTIONS
# ============================================================

print()
print_separator()
print("LOADING PREDICTIONS")
print_separator()

predictions = np.load(
    PREDICTIONS_FILE
)

actual = np.load(
    ACTUAL_FILE
)

predictions = np.asarray(
    predictions
).astype(int)

actual = np.asarray(
    actual
).astype(int)

print()
print("Predictions shape:", predictions.shape)
print("Actual shape     :", actual.shape)


# ============================================================
# BASIC VALIDATION
# ============================================================

if len(predictions) != len(actual):

    raise ValueError(
        "Number of predictions and actual labels do not match."
    )

print()
print("Number of test samples:", len(actual))


# ============================================================
# OVERALL METRICS
# ============================================================

print()
print_separator()
print("OVERALL PERFORMANCE")
print_separator()

accuracy = accuracy_score(
    actual,
    predictions
)

macro_f1 = f1_score(
    actual,
    predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    actual,
    predictions,
    average="weighted",
    zero_division=0
)

macro_precision = precision_score(
    actual,
    predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    actual,
    predictions,
    average="macro",
    zero_division=0
)

print()
print(f"Accuracy          : {accuracy * 100:.2f}%")
print(f"Macro Precision   : {macro_precision:.4f}")
print(f"Macro Recall      : {macro_recall:.4f}")
print(f"Macro F1          : {macro_f1:.4f}")
print(f"Weighted F1       : {weighted_f1:.4f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print_separator()
print("CLASSIFICATION REPORT")
print_separator()

report = classification_report(
    actual,
    predictions,
    labels=[0, 1, 2],
    target_names=["ITW", "CP", "TD"],
    digits=4,
    zero_division=0
)

print()
print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print_separator()
print("CONFUSION MATRIX")
print_separator()

cm = confusion_matrix(
    actual,
    predictions,
    labels=[0, 1, 2]
)

print()
print("Rows = Actual")
print("Columns = Predicted")
print()

print(
    f"{'':12}"
    f"{'ITW':>10}"
    f"{'CP':>10}"
    f"{'TD':>10}"
)

print("-" * 42)

for i in range(3):

    print(
        f"{class_name(i):<12}"
        f"{cm[i, 0]:>10}"
        f"{cm[i, 1]:>10}"
        f"{cm[i, 2]:>10}"
    )


# ============================================================
# PER-CLASS ANALYSIS
# ============================================================

print()
print_separator()
print("PER-CLASS ANALYSIS")
print_separator()

for class_id in [0, 1, 2]:

    class_actual = (
        actual == class_id
    )

    class_predicted = (
        predictions == class_id
    )

    total_actual = np.sum(
        class_actual
    )

    correct = np.sum(
        class_actual & class_predicted
    )

    predicted_as_class = np.sum(
        class_predicted
    )

    recall = safe_divide(
        correct,
        total_actual
    )

    precision = safe_divide(
        correct,
        predicted_as_class
    )

    print()
    print(
        f"{class_name(class_id)}"
    )

    print(
        f"  Actual samples       : {total_actual}"
    )

    print(
        f"  Correct predictions  : {correct}"
    )

    print(
        f"  Predicted as class   : {predicted_as_class}"
    )

    print(
        f"  Recall               : {recall:.4f}"
    )

    print(
        f"  Precision            : {precision:.4f}"
    )


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

print()
print_separator()
print("PREDICTION DISTRIBUTION")
print_separator()

print()

for class_id in [0, 1, 2]:

    actual_count = np.sum(
        actual == class_id
    )

    predicted_count = np.sum(
        predictions == class_id
    )

    print(
        f"{class_name(class_id)}:"
    )

    print(
        f"  Actual     : "
        f"{actual_count} "
        f"({actual_count / len(actual) * 100:.2f}%)"
    )

    print(
        f"  Predicted  : "
        f"{predicted_count} "
        f"({predicted_count / len(predictions) * 100:.2f}%)"
    )


# ============================================================
# ERROR ANALYSIS
# ============================================================

print()
print_separator()
print("ERROR ANALYSIS")
print_separator()

correct_mask = (
    actual == predictions
)

incorrect_mask = (
    actual != predictions
)

correct_count = np.sum(
    correct_mask
)

incorrect_count = np.sum(
    incorrect_mask
)

print()
print(
    f"Correct predictions   : "
    f"{correct_count}"
)

print(
    f"Incorrect predictions : "
    f"{incorrect_count}"
)

print(
    f"Error rate            : "
    f"{incorrect_count / len(actual) * 100:.2f}%"
)


# ============================================================
# ERROR PAIRS
# ============================================================

print()
print_separator()
print("MOST COMMON CONFUSIONS")
print_separator()

error_pairs = []

for actual_class in [0, 1, 2]:

    for predicted_class in [0, 1, 2]:

        if actual_class == predicted_class:

            continue

        count = np.sum(
            (actual == actual_class)
            &
            (predictions == predicted_class)
        )

        error_pairs.append(
            (
                count,
                class_name(actual_class),
                class_name(predicted_class)
            )
        )


error_pairs.sort(
    reverse=True
)

print()

for count, actual_name, predicted_name in error_pairs:

    print(
        f"Actual {actual_name} "
        f"-> Predicted {predicted_name}: "
        f"{count}"
    )


# ============================================================
# LOAD TEST INDICES
# ============================================================

print()
print_separator()
print("PARTICIPANT ANALYSIS")
print_separator()

test_indices = None

if os.path.exists(TEST_INDEX_FILE):

    test_indices = np.load(
        TEST_INDEX_FILE
    )

    test_indices = np.asarray(
        test_indices
    ).astype(int)

    print()
    print(
        "Loaded test indices:",
        test_indices.shape
    )

else:

    print()
    print(
        "[WARNING] test_idx.npy not found."
    )


# ============================================================
# LOAD PARTICIPANT GROUPS
# ============================================================

groups = None

if os.path.exists(GROUPS_FILE):

    groups = np.load(
        GROUPS_FILE,
        allow_pickle=True
    )

    print(
        "Loaded participant groups:",
        groups.shape
    )

else:

    print(
        "[WARNING] groups_gait.npy not found."
    )


# ============================================================
# PARTICIPANT-WISE ANALYSIS
# ============================================================

participant_rows = []

if (
    groups is not None
    and test_indices is not None
):

    if len(groups) <= np.max(test_indices):

        print()
        print(
            "[WARNING] groups_gait.npy does not "
            "contain enough entries for test_idx."
        )

    else:

        test_groups = groups[
            test_indices
        ]

        test_groups = np.asarray(
            test_groups
        )

        unique_participants = np.unique(
            test_groups
        )

        print()
        print(
            "Number of test participants:",
            len(unique_participants)
        )

        print()

        for participant in unique_participants:

            mask = (
                test_groups == participant
            )

            participant_actual = actual[
                mask
            ]

            participant_predictions = predictions[
                mask
            ]

            participant_total = len(
                participant_actual
            )

            participant_correct = np.sum(
                participant_actual
                ==
                participant_predictions
            )

            participant_accuracy = (
                participant_correct
                /
                participant_total
            )

            participant_macro_f1 = f1_score(
                participant_actual,
                participant_predictions,
                average="macro",
                zero_division=0
            )

            participant_rows.append(
                {
                    "Participant": str(participant),
                    "Samples": participant_total,
                    "Correct": participant_correct,
                    "Accuracy": participant_accuracy,
                    "Macro_F1": participant_macro_f1
                }
            )


# ============================================================
# PRINT PARTICIPANT RESULTS
# ============================================================

if len(participant_rows) > 0:

    participant_df = pd.DataFrame(
        participant_rows
    )

    participant_df = participant_df.sort_values(
        by="Accuracy",
        ascending=False
    )

    print_separator()
    print("PARTICIPANT-WISE RESULTS")
    print_separator()

    print()

    for _, row in participant_df.iterrows():

        print(
            f"{row['Participant']:<12}"
            f"Samples={int(row['Samples']):>4}  "
            f"Accuracy={row['Accuracy'] * 100:>6.2f}%  "
            f"Macro F1={row['Macro_F1']:.4f}"
        )


    # ========================================================
    # BEST PARTICIPANTS
    # ========================================================

    print()
    print_separator()
    print("BEST PERFORMING PARTICIPANTS")
    print_separator()

    best_df = participant_df.head(5)

    print()

    for _, row in best_df.iterrows():

        print(
            f"{row['Participant']}: "
            f"{row['Accuracy'] * 100:.2f}%"
        )


    # ========================================================
    # WORST PARTICIPANTS
    # ========================================================

    print()
    print_separator()
    print("WORST PERFORMING PARTICIPANTS")
    print_separator()

    worst_df = participant_df.tail(5)

    print()

    for _, row in worst_df.iterrows():

        print(
            f"{row['Participant']}: "
            f"{row['Accuracy'] * 100:.2f}%"
        )


    # ========================================================
    # SAVE PARTICIPANT RESULTS
    # ========================================================

    participant_df.to_csv(
        "tcn_participant_results.csv",
        index=False
    )

    print()
    print(
        "Participant results saved:"
    )

    print(
        "tcn_participant_results.csv"
    )


else:

    print()
    print(
        "Participant-wise analysis could not be performed."
    )

    print(
        "Make sure test_idx.npy and groups_gait.npy exist."
    )


# ============================================================
# SAVE PREDICTION TABLE
# ============================================================

prediction_df = pd.DataFrame(
    {
        "Actual": actual,
        "Predicted": predictions,
        "Correct": actual == predictions
    }
)

prediction_df["Actual_Name"] = (
    prediction_df["Actual"]
    .map(CLASS_NAMES)
)

prediction_df["Predicted_Name"] = (
    prediction_df["Predicted"]
    .map(CLASS_NAMES)
)


# ============================================================
# ADD PARTICIPANT TO PREDICTION TABLE
# ============================================================

if (
    groups is not None
    and test_indices is not None
):

    test_groups = groups[
        test_indices
    ]

    prediction_df["Participant"] = (
        test_groups.astype(str)
    )


# ============================================================
# SAVE PREDICTIONS CSV
# ============================================================

prediction_df.to_csv(
    "tcn_prediction_analysis.csv",
    index=False
)

print()
print_separator()
print("FILES SAVED")
print_separator()

print()
print(
    "tcn_prediction_analysis.csv"
)

if len(participant_rows) > 0:

    print(
        "tcn_participant_results.csv"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print_separator()
print("FINAL SUMMARY")
print_separator()

print()

print(
    f"Test samples       : {len(actual)}"
)

print(
    f"Test accuracy      : {accuracy * 100:.2f}%"
)

print(
    f"Test Macro F1      : {macro_f1:.4f}"
)

print(
    f"Correct predictions: {correct_count}"
)

print(
    f"Wrong predictions  : {incorrect_count}"
)

print()

print(
    "Main confusion:"
)

if len(error_pairs) > 0:

    count, actual_name, predicted_name = (
        error_pairs[0]
    )

    print(
        f"  {actual_name} -> {predicted_name}: "
        f"{count} samples"
    )

print()
print_separator()
print("ANALYSIS COMPLETE")
print_separator()