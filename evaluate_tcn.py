# ============================================================
# evaluate_tcn.py
#
# COMPLETE TCN EVALUATION SCRIPT
#
# Classes:
#   0 = ITW
#   1 = CP
#   2 = TD
#
# Input:
#   X_gait.npy
#   y_gait.npy
#   train_idx.npy
#   val_idx.npy
#   test_idx.npy
#   tcn_gait_model.pth
#
# TCN architecture:
#   28 -> 64 -> 64 -> 128 -> 128 -> 3
# ============================================================


import os
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_FILE = "X_gait.npy"
LABEL_FILE = "y_gait.npy"

TRAIN_IDX_FILE = "train_idx.npy"
VAL_IDX_FILE = "val_idx.npy"
TEST_IDX_FILE = "test_idx.npy"

MODEL_FILE = "tcn_gait_model.pth"


CLASS_NAMES = [
    "ITW",
    "CP",
    "TD"
]


# ============================================================
# 2. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("TCN MODEL EVALUATION")
print("=" * 60)

print()
print("Device:", device)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print()
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Could not find {DATA_FILE}"
    )

if not os.path.exists(LABEL_FILE):
    raise FileNotFoundError(
        f"Could not find {LABEL_FILE}"
    )

X = np.load(DATA_FILE)
y = np.load(LABEL_FILE)

print()
print("X shape:", X.shape)
print("y shape:", y.shape)


# ============================================================
# 4. LOAD SPLITS
# ============================================================

train_idx = np.load(
    TRAIN_IDX_FILE
)

val_idx = np.load(
    VAL_IDX_FILE
)

test_idx = np.load(
    TEST_IDX_FILE
)

print()
print("Train samples:", len(train_idx))
print("Validation samples:", len(val_idx))
print("Test samples:", len(test_idx))


# ============================================================
# 5. EXTRACT TRAIN / VALIDATION / TEST DATA
# ============================================================

X_train = X[train_idx]
y_train = y[train_idx]

X_val = X[val_idx]
y_val = y[val_idx]

X_test = X[test_idx]
y_test = y[test_idx]


print()
print("Split shapes:")
print("Train:", X_train.shape)
print("Val  :", X_val.shape)
print("Test :", X_test.shape)


# ============================================================
# 6. NORMALIZATION
#
# IMPORTANT:
# Statistics are calculated using TRAINING DATA ONLY.
#
# X shape:
#   samples x time x features
#
# Here:
#   samples = 3946
#   time = 296
#   features = 28
# ============================================================

print()
print("=" * 60)
print("NORMALIZING DATA")
print("=" * 60)

print()
print("Using TRAINING data only...")

# Calculate feature-wise mean/std over:
#   samples AND time
#
# Result:
#   mean shape = (28,)
#   std shape  = (28,)

train_mean = X_train.mean(
    axis=(0, 1),
    keepdims=True
)

train_std = X_train.std(
    axis=(0, 1),
    keepdims=True
)

# Avoid division by zero
train_std = np.where(
    train_std < 1e-8,
    1.0,
    train_std
)


X_train = (
    X_train - train_mean
) / train_std


X_val = (
    X_val - train_mean
) / train_std


X_test = (
    X_test - train_mean
) / train_std


print("Normalization complete.")


# ============================================================
# 7. CONVERT TO FLOAT32
# ============================================================

X_train = X_train.astype(
    np.float32
)

X_val = X_val.astype(
    np.float32
)

X_test = X_test.astype(
    np.float32
)

y_train = y_train.astype(
    np.int64
)

y_val = y_val.astype(
    np.int64
)

y_test = y_test.astype(
    np.int64
)


# ============================================================
# 8. TRANSPOSE FOR PyTorch Conv1D
#
# Original:
#   samples x time x features
#
#   (3946, 296, 28)
#
# TCN expects:
#   samples x channels x time
#
#   (3946, 28, 296)
# ============================================================

X_train = np.transpose(
    X_train,
    (0, 2, 1)
)

X_val = np.transpose(
    X_val,
    (0, 2, 1)
)

X_test = np.transpose(
    X_test,
    (0, 2, 1)
)


print()
print("After transpose:")
print("X_train:", X_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)


# ============================================================
# 9. TCN BLOCK
# ============================================================

class TCNBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation
    ):

        super().__init__()

        padding = (
            kernel_size - 1
        ) * dilation


        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation
        )


        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation
        )


        self.relu = nn.ReLU()


        self.dropout = nn.Dropout(
            0.2
        )


        if in_channels != out_channels:

            self.residual = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1
            )

        else:

            self.residual = nn.Identity()


    def forward(self, x):

        residual = self.residual(x)


        out = self.conv1(x)

        out = out[
            :,
            :,
            :x.size(2)
        ]

        out = self.relu(out)

        out = self.dropout(out)


        out = self.conv2(out)

        out = out[
            :,
            :,
            :x.size(2)
        ]

        out = self.relu(out)

        out = self.dropout(out)


        return out + residual


# ============================================================
# 10. COMPLETE TCN
# ============================================================

class TCN(nn.Module):

    def __init__(
        self,
        num_features=28,
        num_classes=3
    ):

        super().__init__()


        self.network = nn.Sequential(

            TCNBlock(
                num_features,
                64,
                kernel_size=3,
                dilation=1
            ),

            TCNBlock(
                64,
                64,
                kernel_size=3,
                dilation=2
            ),

            TCNBlock(
                64,
                128,
                kernel_size=3,
                dilation=4
            ),

            TCNBlock(
                128,
                128,
                kernel_size=3,
                dilation=8
            )
        )


        self.pool = nn.AdaptiveAvgPool1d(
            1
        )


        self.classifier = nn.Linear(
            128,
            num_classes
        )


    def forward(self, x):

        x = self.network(x)

        x = self.pool(x)

        x = x.squeeze(-1)

        x = self.classifier(x)

        return x


# ============================================================
# 11. CREATE MODEL
# ============================================================

print()
print("=" * 60)
print("CREATING MODEL")
print("=" * 60)

model = TCN(
    num_features=28,
    num_classes=3
).to(device)

print()
print("Model created successfully.")


# ============================================================
# 12. LOAD CHECKPOINT
# ============================================================

print()
print("=" * 60)
print("LOADING TRAINED MODEL")
print("=" * 60)


if not os.path.exists(MODEL_FILE):

    raise FileNotFoundError(
        f"Could not find {MODEL_FILE}"
    )


checkpoint = torch.load(
    MODEL_FILE,
    map_location=device,
    weights_only=False
)


# ------------------------------------------------------------
# Handle different checkpoint formats
# ------------------------------------------------------------

if isinstance(
    checkpoint,
    dict
) and "model_state_dict" in checkpoint:

    print()
    print(
        "Checkpoint contains "
        "model_state_dict."
    )

    state_dict = checkpoint[
        "model_state_dict"
    ]

else:

    print()
    print(
        "Checkpoint contains "
        "direct model state_dict."
    )

    state_dict = checkpoint


# ------------------------------------------------------------
# Load model weights
# ------------------------------------------------------------

try:

    model.load_state_dict(
        state_dict
    )

except RuntimeError as e:

    print()
    print("=" * 60)
    print("MODEL ARCHITECTURE MISMATCH")
    print("=" * 60)

    print()
    print(e)

    print()
    print(
        "The saved model and current "
        "TCN architecture do not match."
    )

    raise


model.eval()


print()
print(
    "Model loaded successfully."
)


# ============================================================
# 13. CONVERT TEST DATA TO TORCH
# ============================================================

X_test_tensor = torch.from_numpy(
    X_test
).to(device)


y_test_tensor = torch.from_numpy(
    y_test
).to(device)


# ============================================================
# 14. TEST MODEL
# ============================================================

print()
print("=" * 60)
print("TESTING ON UNSEEN PARTICIPANTS")
print("=" * 60)


all_predictions = []


with torch.no_grad():

    # Process in batches to avoid memory issues
    batch_size = 64

    for start in range(
        0,
        len(X_test_tensor),
        batch_size
    ):

        end = min(
            start + batch_size,
            len(X_test_tensor)
        )

        batch = X_test_tensor[
            start:end
        ]

        outputs = model(
            batch
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


y_pred = np.array(
    all_predictions
)


# ============================================================
# 15. ACCURACY
# ============================================================

test_accuracy = accuracy_score(
    y_test,
    y_pred
)


test_macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)


# ============================================================
# 16. RESULTS
# ============================================================

print()
print("=" * 60)
print("FINAL TCN TEST RESULTS")
print("=" * 60)

print()
print(
    f"Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Test Macro F1: "
    f"{test_macro_f1:.4f}"
)


# ============================================================
# 17. CLASSIFICATION REPORT
# ============================================================

print()
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print()

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2]
)


print()
print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print()
print("Rows = Actual")
print("Columns = Predicted")
print()

print(
    f"{'':10s}"
    f"{'ITW':>8s}"
    f"{'CP':>8s}"
    f"{'TD':>8s}"
)

print("-" * 34)

for i, name in enumerate(
    CLASS_NAMES
):

    print(
        f"{name:10s}"
        f"{cm[i, 0]:8d}"
        f"{cm[i, 1]:8d}"
        f"{cm[i, 2]:8d}"
    )


# ============================================================
# 19. BASELINE
# ============================================================

unique, counts = np.unique(
    y_test,
    return_counts=True
)

majority_class = unique[
    np.argmax(counts)
]

baseline_accuracy = (
    counts.max()
    / len(y_test)
)


print()
print("=" * 60)
print("BASELINE COMPARISON")
print("=" * 60)

print()

print(
    "Majority class:",
    CLASS_NAMES[majority_class]
)

print(
    f"Baseline accuracy: "
    f"{baseline_accuracy * 100:.2f}%"
)

print(
    f"TCN accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Difference: "
    f"{(test_accuracy - baseline_accuracy) * 100:.2f}%"
)


# ============================================================
# 20. SAVE PREDICTIONS
# ============================================================

np.save(
    "tcn_test_predictions.npy",
    y_pred
)

np.save(
    "tcn_test_actual.npy",
    y_test
)


print()
print("=" * 60)
print("PREDICTIONS SAVED")
print("=" * 60)

print()
print(
    "tcn_test_predictions.npy"
)

print(
    "tcn_test_actual.npy"
)


# ============================================================
# 21. FINISHED
# ============================================================

print()
print("=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)