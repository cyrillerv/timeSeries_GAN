
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


class TimeGAN_Component(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, norm=True):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.norm = norm
        # batch_first=True est vital pour respecter les dimensions [Batch, Seq, Dim]
        self.rnn = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_dim, output_dim)
        if self.norm :
            self.tanh = nn.Tanh()

    def forward(self, x, hidden_state=None):
        # Retourne (Output, Hidden_State) pour permettre le Warm-Start
        out, h_new = self.rnn(x, hidden_state)
        out = self.linear(out)
        if self.norm :
            out = self.tanh(out)
        return out, h_new
    
    