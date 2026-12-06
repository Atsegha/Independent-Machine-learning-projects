
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import cv2

import os

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# Resample data to hourly and also convert power measurments to actual energy comsumption
def resample_hourly_energy(df):
    
    # Ensure the index column is Datetimeobject
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame must have a DatetimeIndex.")

    df = df.sort_index()

    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps found.")

    # Calculate energy consumption ( in kWh): Energy = power (kw) * time (h). This means substituting 15 min for 0.25 h
    energy_kwh = df * 0.25                                 # Energies in kwh; 0.25 hours intervals (15 minutes interval)
    
    # Group measurements into hourly intervals
    hourly_grouped = energy_kwh.resample("1h")

    # Hourly representation of the DataFrame
    hourly_energy = hourly_grouped.sum(min_count=4)        # Hourly representation of energy consumption for each grouped (resampled) faction

    # Retain only complete hours with four measurements (Not necessary since 'min_count = 4' in the previous line)
    hourly_energy = hourly_energy.where(hourly_grouped.count() == 4)     # NOT NECESSARY since min_count = 4 in the previous line

    return hourly_energy


# Define a function that creates a new DataFrame with week and seasonal features to potentially help the network learn faster - Use only if Pearson corr is good
def df_with_moreFeatures (df):                                                       # df.index must be a Datetime object
    
    # First, create a copy
    df_lstm = df.copy()
    
    # Extract hour of the day
    hour = df_lstm.index.hour
    
    # Extract day of the week (Monday = 0, Sunday = 6)
    day = df_lstm.index.dayofweek
    
    # Extract day of the year
    day_year = df_lstm.index.dayofyear
    
    # Hour of the day: cyclic encoding
    df_lstm['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    df_lstm['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    
    # Day of the week: cyclic encoding
    df_lstm['day_sin'] = np.sin(2 * np.pi * day / 7)
    df_lstm['day_cos'] = np.cos(2 * np.pi * day / 7)
    
    # Weekend indicator
    df_lstm['weekend'] = (day >= 5).astype(int)
    
    # Annual cycle
    df_lstm['year_sin'] = np.sin(2 * np.pi * (day_year - 1) / 365.25)
    df_lstm['year_cos'] = np.cos(2 * np.pi * (day_year - 1) / 365.25)
    
    return df_lstm


# Function that converts DataFrame to numpy data
def pandas_to_numpy (df):
    # get columns
    colns = []
    for i in df.columns:
        colns.append (i)

    # convert data to numpy
    data = df[colns].to_numpy(dtype = np.float32)
    
    return data


# split ratio function. train_test() is not suitable here because we want chronological spliting.
def split_ratio (data_np, train_ratio, val_ratio):
    # Define the length of each set
    N_total = data_np.shape[0]
    N_train = int(N_total * train_ratio)
    N_val = int(N_total * val_ratio)
    
    # Now split the data accordingly
    train_set = data_np[:N_train]
    val_set = data_np[N_train:N_train + N_val]
    test_set = data_np[N_train + N_val:]                        # The rest of the data

    return train_set, val_set, test_set


# Scaler instance and data transformation
def scaler_transformation (tr_data, v_data, ts_data):
    # Scaler instance
    scaler = StandardScaler ()
    
    # Fit using only the training set
    scaler.fit (tr_data)
    
    # Now apply to transform all data categories
    tr_data_trans = scaler.transform(tr_data).astype(np.float32)      # np.float32 because it saves memory
    v_data_trans = scaler.transform(v_data).astype(np.float32)
    ts_data_trans = scaler.transform(ts_data).astype(np.float32)
    
    return tr_data_trans, v_data_trans, ts_data_trans, scaler


# Define a function that creates the sequences for the model
# (A) non-overlapping sequence
def create_sequence_non_overlapping(data_np, seq_length = 168, forecasting_horizon = 24):

    start = 0

    x_sequence = []
    y_sequence = []

    total_seq = len(data_np) // (seq_length + forecasting_horizon)

    for i in range(total_seq):

        x_seq = data_np[start:start + seq_length]

        y_seq = data_np[start + seq_length:start + seq_length + forecasting_horizon]

        x_sequence.append(x_seq)
        y_sequence.append(y_seq)

        start += seq_length + forecasting_horizon

    x_sequence = np.array(x_sequence, dtype=np.float32)
    y_sequence = np.array(y_sequence, dtype=np.float32)

    return x_sequence, y_sequence


# (B) overlapping sequence - Create a 6-days overlapping sequence in successive samples (examples)
def create_sequence_overlapping(data_np, seq_length = 168, forecasting_horizon = 24, stride = 24):

    x_sequence = []
    y_sequence = []

    total_seq = (len(data_np) - seq_length - forecasting_horizon) // stride + 1

    for i in range(total_seq):

        start = i * stride                                      # A stride of 24 refers to 1-day step.

        x_seq = data_np[start:start + seq_length]

        y_seq = data_np[
            start + seq_length:
            start + seq_length + forecasting_horizon
        ]

        x_sequence.append(x_seq)
        y_sequence.append(y_seq)

    x_sequence = np.array(x_sequence, dtype=np.float32)
    y_sequence = np.array(y_sequence, dtype=np.float32)

    return x_sequence, y_sequence


# Function for data length mistch
def check_data_length_mismatch (x_data, y_data):
    if len(x_data) != len(y_data):
        print('Data mismatch')
    else:
        print('All is in order')


# Get the tes predictions and convert to numpy
def get_test_pred (the_model_in_val, test_set_loader):
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
    
        for X_batch, Y_batch in test_set_loader:
    
            predictions = the_model_in_val(X_batch)
    
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(Y_batch.cpu().numpy())

    # Concatenate the batches
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    return all_predictions, all_targets


# Reverse Transformation
def reverse_transformation (all_pred, all_targ, transformation_fnc):
    # Predictions: 3D to 2D
    predictions_2d = all_pred.reshape(-1, 3)
    
    # Actual targets: 3D to 2D
    targets_2d = all_targ.reshape(-1, 3)
    
    # Reverse standardization
    predictions_original = transformation_fnc.inverse_transform(predictions_2d)
    targets_original = transformation_fnc.inverse_transform(targets_2d)
    
    # Restore 3D shapes
    predictions_original = predictions_original.reshape(-1, 24, 3)
    targets_original = targets_original.reshape(-1, 24, 3)
    
    return predictions_original, targets_original


#############################################################################################################################
############## Statefull_RNN_LSTM ###########################################################################################
#############################################################################################################################

#StatefullRNN_LSTM does not need overlapping sequences. The hidden and cell states are already carrying information across during training
def create_stateful_sequences(data_np, initial_history_length = 168,
                              chunk_length = 24):

    X_sequence = []
    Y_sequence = []

    # First forecast: use 168 hours as input
    X_sequence.append(data_np[:initial_history_length])

    Y_sequence.append(data_np[initial_history_length:initial_history_length + chunk_length])

    # Subsequent forecasts: use consecutive 24-hour input chunks
    for start in range(initial_history_length, 
                       len(data_np) - 2 * chunk_length + 1, 
                       chunk_length):

        X_sequence.append(data_np[start:start + chunk_length])

        Y_sequence.append(data_np[start + chunk_length:start + 2 * chunk_length])

    return X_sequence, Y_sequence


# We have to create this class for converting to tensor simply because the inputs have varrying length; first is different from others. We to customise a fnc 
class StatefulDataset(Dataset):

    def __init__(self, X_sequence, Y_sequence):
        self.X_sequence = X_sequence
        self.Y_sequence = Y_sequence

    def __len__(self):
        return len(self.X_sequence)

    def __getitem__(self, index):
        return self.X_sequence[index], self.Y_sequence[index]


def evaluate_test_data ():
    model_stateful.eval()
    
    test_predictions = []
    test_targets = []
    
    hidden = None
    
    with torch.no_grad():
    
        for x_batch, y_batch in test_loader_stateful:
    
            predictions, hidden = model_stateful(x_batch, hidden)
    
            test_predictions.append(predictions.numpy())
            test_targets.append(y_batch.numpy())
    
    
    # Combine predictions and targets
    all_preds_scaled = np.concatenate(test_predictions, axis=0)
    all_targs_scaled = np.concatenate(test_targets, axis=0)
    
    print("Predictions:", all_preds_scaled.shape)
    print("Targets:", all_targs_scaled.shape)

    return all_preds_scaled, all_targs_scaled






