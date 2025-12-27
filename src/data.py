import yfinance as yf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


def data_loading() :
    stock_data = yf.download(["GOOGL"], period="max", interval="1d", auto_adjust=False)
    data_training_raw = stock_data.pct_change().dropna().copy()
    data_training = data_training_raw.values.reshape(-1, 6)

    return data_training


def create_dataloader(raw_data, seq_len, batch_size):
    """Crée le DataLoader avec fenêtre glissante."""
    # 1. Normalisation (Crucial pour Tanh)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    data_norm = scaler.fit_transform(raw_data)

    # 2. Découpage
    sequences = []
    for i in range(len(data_norm) - seq_len):
        sequences.append(data_norm[i : i + seq_len])
    
    # 3. Conversion PyTorch
    X_data = torch.Tensor(np.array(sequences))
    
    dataset = TensorDataset(X_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    return dataloader, scaler