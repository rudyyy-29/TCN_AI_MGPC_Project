import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 60)
print("TCN GAIT CLASSIFICATION")
print("=" * 60)

print("\nLoading dataset...")

X = np.load("X_gait.npy")
y = np.load("y_gait.npy")

train_idx = np.load("train_idx.npy")
val_idx = np.load("val_idx.npy")
test_idx = np.load("test_idx.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("Train:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))


# ============================================================
# 2. USE PARTICIPANT-WISE SPLITS
# ============================================================

X_train = X[train_idx]
y_train = y[train_idx]

X_val = X[val_idx]
y_val = y[val_idx]

X_test = X[test_idx]
y_test = y[test_idx]

print("\nSplit shapes:")
print("Train:", X_train.shape)
print("Val  :", X_val.shape)
print("Test :", X_test.shape)


# ============================================================
# 3. NORMALIZATION
# ============================================================

print("\nNormalizing data using TRAINING data only...")

mean = X_train.mean(
    axis=(0, 1),
    keepdims=True
)

std = X_train.std(
    axis=(0, 1),
    keepdims=True
)

std[std == 0] = 1

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

print("Normalization complete.")


# ============================================================
# 4. CONVERT TO CHANNEL-FIRST FORMAT
# ============================================================

# Original:
# samples × time × features
#
# Example:
# 5465 × 296 × 28
#
# PyTorch Conv1D expects:
# samples × channels × time
#
# Therefore:
# 5465 × 28 × 296

X_train = np.transpose(X_train, (0, 2, 1))
X_val = np.transpose(X_val, (0, 2, 1))
X_test = np.transpose(X_test, (0, 2, 1))

print("\nAfter transpose:")
print("Train:", X_train.shape)
print("Val  :", X_val.shape)
print("Test :", X_test.shape)


# ============================================================
# 5. CONVERT TO PYTORCH TENSORS
# ============================================================

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train,
    dtype=torch.long
)

y_val = torch.tensor(
    y_val,
    dtype=torch.long
)

y_test = torch.tensor(
    y_test,
    dtype=torch.long
)


# ============================================================
# 6. DATALOADERS
# ============================================================

train_dataset = TensorDataset(
    X_train,
    y_train
)

val_dataset = TensorDataset(
    X_val,
    y_val
)

test_dataset = TensorDataset(
    X_test,
    y_test
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)


# ============================================================
# TCN MODEL
# ============================================================

import torch
import torch.nn as nn


class TCNBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation
    ):

        super().__init__()

        padding = (kernel_size - 1) * dilation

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

        self.dropout = nn.Dropout(0.2)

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

        # Remove extra padded time steps
        out = out[:, :, :x.size(2)]

        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)

        # Remove extra padded time steps
        out = out[:, :, :x.size(2)]

        out = self.relu(out)
        out = self.dropout(out)

        return out + residual


# ============================================================
# COMPLETE TCN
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

        self.pool = nn.AdaptiveAvgPool1d(1)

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
# 9. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)


# ============================================================
# 10. CREATE MODEL
# ============================================================

model = TCN(
    num_features=28,
    num_classes=3
)

model = model.to(device)

print("\nModel created successfully.")


# ============================================================
# 11. CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

class_counts = np.bincount(
    y_train.cpu().numpy(),
    minlength=3
)

weights = len(y_train) / (
    3 * class_counts
)

weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(device)

print("Class counts:", class_counts)
print("Class weights:", weights)


criterion = nn.CrossEntropyLoss(
    weight=weights
)


# ============================================================
# 12. OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ============================================================
# 13. TRAINING SETTINGS
# ============================================================

epochs = 30

# IMPORTANT:
# We now select the best model using validation
# MACRO F1 rather than validation accuracy.

best_val_f1 = 0.0

print("\n==============================")
print("STARTING TRAINING")
print("==============================")


# ============================================================
# 14. TRAINING LOOP
# ============================================================

for epoch in range(epochs):


    # ========================================================
    # TRAIN
    # ========================================================

    model.train()

    train_correct = 0
    train_total = 0
    train_loss = 0.0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        predictions = outputs.argmax(
            dim=1
        )

        train_total += labels.size(0)

        train_correct += (
            predictions == labels
        ).sum().item()


    train_accuracy = (
        100 * train_correct / train_total
    )

    train_loss /= len(train_loader)


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    val_predictions = []
    val_labels = []


    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(
                outputs,
                labels
            )

            val_loss += loss.item()

            predictions = outputs.argmax(
                dim=1
            )

            val_total += labels.size(0)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_predictions.extend(
                predictions.cpu().numpy()
            )

            val_labels.extend(
                labels.cpu().numpy()
            )


    val_accuracy = (
        100 * val_correct / val_total
    )

    val_loss /= len(val_loader)


    # ========================================================
    # VALIDATION MACRO F1
    # ========================================================

    val_f1 = f1_score(
        val_labels,
        val_predictions,
        average="macro"
    )


    # ========================================================
    # PRINT EPOCH RESULTS
    # ========================================================

    print(
        f"Epoch [{epoch + 1:02d}/{epochs}] "
        f"Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Acc: {val_accuracy:.2f}% "
        f"Val Macro F1: {val_f1:.4f}"
    )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "mean": mean,
                "std": std,
                "best_val_f1": best_val_f1
            },
            "tcn_gait_model_best.pth"
        )

        print(
            f"  -> Best model saved "
            f"(Val Macro F1: {val_f1:.4f})"
        )


# ============================================================
# 15. LOAD BEST MODEL
# ============================================================

print("\n==============================")
print("LOADING BEST MODEL")
print("==============================")

checkpoint = torch.load(
    "tcn_gait_model_best.pth",
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print(
    "Best validation macro F1:",
    f"{best_val_f1:.4f}"
)


# ============================================================
# 16. TEST ON UNSEEN PARTICIPANTS
# ============================================================

print("\n==============================")
print("TESTING ON UNSEEN PARTICIPANTS")
print("==============================")

model.eval()

all_predictions = []
all_labels = []


with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)

        predictions = outputs.argmax(
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


# ============================================================
# 17. FINAL TEST METRICS
# ============================================================

test_accuracy = (
    100
    * np.mean(
        np.array(all_predictions)
        == np.array(all_labels)
    )
)

test_macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro"
)


print("\n========================================")
print("FINAL TCN TEST RESULTS")
print("========================================")

print(
    f"\nTest Accuracy: {test_accuracy:.2f}%"
)

print(
    f"Test Macro F1: {test_macro_f1:.4f}"
)


# ============================================================
# 18. CLASSIFICATION REPORT
# ============================================================

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=[
            "ITW",
            "CP",
            "TD"
        ],
        digits=4
    )
)


# ============================================================
# 19. CONFUSION MATRIX
# ============================================================

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

print("\nRows = Actual")
print("Columns = Predicted\n")

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print(
    "          ITW    CP     TD"
)

print(
    "--------------------------------"
)

print(
    f"ITW      {cm[0,0]:4d}  "
    f"{cm[0,1]:4d}  "
    f"{cm[0,2]:4d}"
)

print(
    f"CP       {cm[1,0]:4d}  "
    f"{cm[1,1]:4d}  "
    f"{cm[1,2]:4d}"
)

print(
    f"TD       {cm[2,0]:4d}  "
    f"{cm[2,1]:4d}  "
    f"{cm[2,2]:4d}"
)


# ============================================================
# 20. BASELINE COMPARISON
# ============================================================

print("\n========================================")
print("BASELINE COMPARISON")
print("========================================")

unique, counts = np.unique(
    y_test.numpy(),
    return_counts=True
)

majority_class = unique[
    np.argmax(counts)
]

baseline_accuracy = (
    100
    * np.max(counts)
    / len(y_test)
)

difference = (
    test_accuracy
    - baseline_accuracy
)

class_names = {
    0: "ITW",
    1: "CP",
    2: "TD"
}

print(
    "Majority class:",
    class_names[int(majority_class)]
)

print(
    f"Baseline accuracy: "
    f"{baseline_accuracy:.2f}%"
)

print(
    f"TCN accuracy: "
    f"{test_accuracy:.2f}%"
)

print(
    f"Difference: "
    f"{difference:+.2f}%"
)


# ============================================================
# 21. SAVE FINAL MODEL
# ============================================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "best_val_f1": best_val_f1,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1
    },
    "tcn_gait_model.pth"
)


print("\n========================================")
print("MODEL SAVED")
print("========================================")

print("tcn_gait_model.pth")

print("\nDONE!")