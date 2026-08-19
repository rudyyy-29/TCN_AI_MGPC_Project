import pandas as pd
import numpy as np
import os

# ============================================================
# DATASET LOCATION
# ============================================================

DATASET_PATH = r"E:\MGPC DATASET\DATASET"


# ============================================================
# CLASS LABELS
# ============================================================

CLASS_LABELS = {
    "ITW": 0,
    "CP": 1,
    "TD": 2
}


# ============================================================
# SAMPLING INFORMATION
# ============================================================

EMG_RATE = 1259.2593
IMU_RATE = 148.1481


# ============================================================
# WINDOW SETTINGS
# ============================================================

WINDOW_SECONDS = 2

WINDOW_SIZE = int(IMU_RATE * WINDOW_SECONDS)

OVERLAP = 0.5

STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP))


# ============================================================
# COLUMN NAMES
# ============================================================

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


# ============================================================
# SENSOR COLUMNS
# ============================================================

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


# ============================================================
# STORAGE FOR COMPLETE DATASET
# ============================================================

all_windows = []
all_labels = []
all_groups = []

file_count = 0


# ============================================================
# START PROCESSING
# ============================================================

print("\n==============================================")
print("MULTIMODAL GAIT DATASET PROCESSING")
print("==============================================")

print("Dataset:", DATASET_PATH)

print("\nWindow size:", WINDOW_SIZE)
print("Step size:", STEP_SIZE)


# ============================================================
# PROCESS EACH CLASS
# ============================================================

for class_name, label in CLASS_LABELS.items():

    class_path = os.path.join(
        DATASET_PATH,
        class_name
    )

    print("\n----------------------------------------------")
    print("CLASS:", class_name)
    print("LABEL:", label)
    print("----------------------------------------------")


    if not os.path.exists(class_path):

        print("WARNING: Folder not found:", class_path)

        continue


    # Find every CSV inside participant folders
    csv_files = []

    for root, dirs, files in os.walk(class_path):

        for file in files:

            if file.lower().endswith(".csv"):

                csv_files.append(
                    os.path.join(root, file)
                )


    print("CSV files found:", len(csv_files))


    # ========================================================
    # PROCESS EACH CSV
    # ========================================================

    for file_path in csv_files:

        try:

            print("\nProcessing:")
            print(file_path)
            # ------------------------------------------------
            # Identify participant / subject
            # ------------------------------------------------

            participant_id = os.path.basename(
                os.path.dirname(file_path)
            )

            # Include class to make group IDs unique
            group_id = f"{class_name}_{participant_id}"

            print("Participant:", participant_id)

            # ------------------------------------------------
            # Load CSV
            # ------------------------------------------------

            data = pd.read_csv(
                file_path,
                sep=";",
                skiprows=7,
                header=None,
                names=columns
            )


            # ------------------------------------------------
            # Convert values to numeric
            # ------------------------------------------------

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


            # ------------------------------------------------
            # Extract EMG
            # ------------------------------------------------

            emg_data = (
                data[emg_columns]
                .dropna()
                .reset_index(drop=True)
            )


            # ------------------------------------------------
            # Extract IMU
            # ------------------------------------------------

            imu_data = (
                data[imu_columns]
                .dropna()
                .reset_index(drop=True)
            )


            # ------------------------------------------------
            # Check enough data
            # ------------------------------------------------

            if len(emg_data) < 10:

                print("Skipping: insufficient EMG data")

                continue


            if len(imu_data) < WINDOW_SIZE:

                print("Skipping: insufficient IMU data")

                continue


            # ------------------------------------------------
            # Create time axes
            # ------------------------------------------------

            emg_time = (
                np.arange(len(emg_data))
                / EMG_RATE
            )


            imu_time = (
                np.arange(len(imu_data))
                / IMU_RATE
            )


            # ------------------------------------------------
            # Synchronize EMG to IMU
            # ------------------------------------------------

            synchronized_emg = pd.DataFrame()


            for column in emg_columns:

                synchronized_emg[column] = np.interp(
                    imu_time,
                    emg_time,
                    emg_data[column].values
                )


            # ------------------------------------------------
            # Combine EMG + IMU
            # ------------------------------------------------

            synchronized_data = pd.concat(
                [
                    synchronized_emg,
                    imu_data.reset_index(drop=True)
                ],
                axis=1
            )


            # ------------------------------------------------
            # Convert to NumPy
            # ------------------------------------------------

            signal_data = synchronized_data.values


            # ------------------------------------------------
            # Create windows
            # ------------------------------------------------

            file_windows = 0


            for start in range(
                0,
                len(signal_data) - WINDOW_SIZE + 1,
                STEP_SIZE
            ):

                end = start + WINDOW_SIZE

                window = signal_data[start:end]


                # Add window
                all_windows.append(window)

                # Add class label
                all_labels.append(label)

                # Add participant / subject group
                all_groups.append(group_id)


                file_windows += 1


            print(
                "Samples:",
                len(signal_data),
                "| Windows:",
                file_windows
            )


            file_count += 1


        except Exception as e:

            print("\nERROR processing file:")
            print(file_path)

            print("Error:", e)


# ============================================================
# CONVERT TO NUMPY
# ============================================================

X = np.array(all_windows)

y = np.array(all_labels)

groups = np.array(all_groups)


# ============================================================
# FINAL DATASET INFORMATION
# ============================================================

print("\n\n==============================================")
print("DATASET PROCESSING COMPLETE")
print("==============================================")


print("\nFiles processed:", file_count)

print("\nX shape:")
print(X.shape)

print("\ny shape:")
print(y.shape)

print("\ngroups shape:")
print(groups.shape)

print("\nUnique participants:")
print(len(np.unique(groups)))

# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\n==============================================")
print("CLASS DISTRIBUTION")
print("==============================================")


for class_name, label in CLASS_LABELS.items():

    count = np.sum(y == label)

    print(
        class_name,
        "->",
        count,
        "windows"
    )


# ============================================================
# SAVE DATASET
# ============================================================

np.save("X_gait.npy", X)

np.save("y_gait.npy", y)

np.save("groups_gait.npy", groups)


print("\n==============================================")
print("DATASET SAVED")
print("==============================================")

print("X_gait.npy")
print("y_gait.npy")
print("groups_gait.npy")

print("\nDone!")