import pandas as pd
import numpy as np

# ==========================================
# 1. File
# ==========================================

file_path = "P01-240109-T2-GAIT-EMG-DELSYS-01.csv"


# ==========================================
# 2. Column names
# ==========================================

columns = [
    "TA_Left_EMG",
    "TA_Left_ACC_X",
    "TA_Left_ACC_Y",
    "TA_Left_ACC_Z",
    "TA_Left_GYRO_X",
    "TA_Left_GYRO_Y",
    "TA_Left_GYRO_Z",

    "TA_Right_EMG",
    "TA_Right_ACC_X",
    "TA_Right_ACC_Y",
    "TA_Right_ACC_Z",
    "TA_Right_GYRO_X",
    "TA_Right_GYRO_Y",
    "TA_Right_GYRO_Z",

    "GM_Left_EMG",
    "GM_Left_ACC_X",
    "GM_Left_ACC_Y",
    "GM_Left_ACC_Z",
    "GM_Left_GYRO_X",
    "GM_Left_GYRO_Y",
    "GM_Left_GYRO_Z",

    "GM_Right_EMG",
    "GM_Right_ACC_X",
    "GM_Right_ACC_Y",
    "GM_Right_ACC_Z",
    "GM_Right_GYRO_X",
    "GM_Right_GYRO_Y",
    "GM_Right_GYRO_Z"
]


# ==========================================
# 3. Load CSV
# ==========================================

data = pd.read_csv(
    file_path,
    sep=";",
    skiprows=7,
    header=None,
    names=columns
)


# ==========================================
# 4. Convert values to numbers
# ==========================================

for column in data.columns:

    data[column] = (
        data[column]
        .astype(str)
        .str.replace(",", ".", regex=False)
    )

    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )


# ==========================================
# 5. Separate EMG and IMU
# ==========================================

emg_columns = [
    "TA_Left_EMG",
    "TA_Right_EMG",
    "GM_Left_EMG",
    "GM_Right_EMG"
]

imu_columns = [
    "TA_Left_ACC_X",
    "TA_Left_ACC_Y",
    "TA_Left_ACC_Z",
    "TA_Left_GYRO_X",
    "TA_Left_GYRO_Y",
    "TA_Left_GYRO_Z",

    "TA_Right_ACC_X",
    "TA_Right_ACC_Y",
    "TA_Right_ACC_Z",
    "TA_Right_GYRO_X",
    "TA_Right_GYRO_Y",
    "TA_Right_GYRO_Z",

    "GM_Left_ACC_X",
    "GM_Left_ACC_Y",
    "GM_Left_ACC_Z",
    "GM_Left_GYRO_X",
    "GM_Left_GYRO_Y",
    "GM_Left_GYRO_Z",

    "GM_Right_ACC_X",
    "GM_Right_ACC_Y",
    "GM_Right_ACC_Z",
    "GM_Right_GYRO_X",
    "GM_Right_GYRO_Y",
    "GM_Right_GYRO_Z"
]


# ==========================================
# 6. Extract valid EMG and IMU data
# ==========================================

emg_data = data[emg_columns].dropna().reset_index(drop=True)

imu_data = data[imu_columns].dropna().reset_index(drop=True)


print("======================================")
print("ORIGINAL DATA")
print("======================================")

print("EMG samples:", len(emg_data))
print("IMU samples:", len(imu_data))


# ==========================================
# 7. Sampling frequencies
# ==========================================

EMG_RATE = 1259.2593
IMU_RATE = 148.1481


# ==========================================
# 8. Create time axes
# ==========================================

emg_time = np.arange(len(emg_data)) / EMG_RATE

imu_time = np.arange(len(imu_data)) / IMU_RATE


# ==========================================
# 9. Synchronize EMG to IMU time points
# ==========================================

synchronized_emg = pd.DataFrame()

for column in emg_columns:

    synchronized_emg[column] = np.interp(
        imu_time,
        emg_time,
        emg_data[column].values
    )


# ==========================================
# 10. Combine EMG + IMU
# ==========================================

synchronized_data = pd.concat(
    [
        synchronized_emg,
        imu_data.reset_index(drop=True)
    ],
    axis=1
)


# ==========================================
# 11. Check result
# ==========================================

print("\n======================================")
print("SYNCHRONIZATION COMPLETE")
print("======================================")

print(
    "Synchronized data shape:",
    synchronized_data.shape
)

print(
    "\nNumber of features:",
    len(synchronized_data.columns)
)

print("\nFirst 5 rows:")

print(
    synchronized_data.head()
)


# ==========================================
# 12. Check for missing values
# ==========================================

print("\nMissing values:")

print(
    synchronized_data.isna().sum().sum()
)
# ==========================================
# 13. Create time windows
# ==========================================

WINDOW_SECONDS = 2
OVERLAP = 0.5

WINDOW_SIZE = int(IMU_RATE * WINDOW_SECONDS)
STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP))

print("\n======================================")
print("CREATING TIME WINDOWS")
print("======================================")

print("Window size:", WINDOW_SIZE, "samples")
print("Step size:", STEP_SIZE, "samples")


# Convert synchronized data to NumPy
signal_data = synchronized_data.values


# Store windows here
windows = []


# Create overlapping windows
for start in range(
    0,
    len(signal_data) - WINDOW_SIZE + 1,
    STEP_SIZE
):

    end = start + WINDOW_SIZE

    window = signal_data[start:end]

    windows.append(window)


# Convert list to NumPy array
X = np.array(windows)


# ==========================================
# 14. Display window information
# ==========================================

print("\nNumber of windows:", len(X))

print("Shape of X:", X.shape)

print(
    "\nEach window contains:",
    X.shape[1],
    "time points ×",
    X.shape[2],
    "features"
)
# ==========================================
# 15. Create labels
# ==========================================

# This recording belongs to Cerebral Palsy (CP)
LABEL = 1

# Create one label for every window
Y = np.full(len(X), LABEL)

print("\n======================================")
print("LABELS CREATED")
print("======================================")

print("Number of windows:", len(X))
print("Label value:", LABEL)
print("Class: Cerebral Palsy (CP)")
print("Y shape:", Y.shape)

print("\nY:")
print(Y)