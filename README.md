1. main.py — Raw Data Processing
EMG
Left Tibialis Anterior
Right Tibialis Anterior
Left Gastrocnemius
Right Gastrocnemius
IMU

For each muscle/sensor location, it uses:

Accelerometer X/Y/Z
Gyroscope X/Y/Z

========================================================================================================================
2. Time-window creation: requirement(not specified)                      //not understood concept
3. prepare_dataset.py: take the processed recordings and construct the machine-learning dataset
4. split_dataset.py: handles the division of your dataset into:- Training set , Validation set , Testing set
5. **train_tcn.py:** This is the core AI/model-training file.** Temporal Convolutional Network. Instead of treating the data as ordinary tabular data, the TCN learns the patterns across the time dimension (window sizes)**.
6. evaluate_tcn.py: evaluates the trained model.
7. analyze_dataset.py: analysis of our provided Dataset that needs to be fed in the TCN model
8. inspect_delsys_structure.py
   inspect_features.py
   check_delsys_quality.py ::checks data quality(actually not required) and prepares of Machine Learning(in case-TCN)               //under-required files     
