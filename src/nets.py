"""
Shared deep-learning code (LSTM and 1D-CNN), used by BOTH the batch run in
models.py and the streaming run in stream_models.py, so the two behave the same.

Torch is imported inside the functions, so this file imports cleanly even when
torch is not installed.
"""

import numpy as np

import config


# ---------- Standardization (fit on training data only) ----------

def fit_scaler(values):
    mu = float(np.mean(values))
    sd = float(np.std(values)) or 1.0
    return {"mu": mu, "sd": sd}


def scale(x, scaler):
    return ((np.asarray(x, dtype=np.float64) - scaler["mu"]) / scaler["sd"]).astype(np.float32)


def unscale(y, scaler):
    return np.asarray(y, dtype=np.float64) * scaler["sd"] + scaler["mu"]


# ---------- Networks ----------

def make_lstm(hidden_size):
    import torch
    import torch.nn as nn

    torch.manual_seed(config.RANDOM_SEED)

    class LSTMForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):                     # x: (batch, window, 1)
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    return LSTMForecaster()


def make_cnn():
    import torch
    import torch.nn as nn

    torch.manual_seed(config.RANDOM_SEED)

    class CNNForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(16, 8, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(8, 1)

        def forward(self, x):                     # x: (batch, 1, window)
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            return self.fc(self.pool(x).squeeze(-1))

    return CNNForecaster()


# ---------- Training and prediction ----------

def train_net(model, X, y, epochs, batch_size, lr, channel_first):
    """Mini-batch Adam on standardized windows. (The earlier version used one
    full-batch step per epoch, which barely trained the network.)"""
    import torch
    import torch.nn as nn

    Xt = torch.tensor(X).unsqueeze(1 if channel_first else -1)
    yt = torch.tensor(y).unsqueeze(-1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(config.RANDOM_SEED)

    model.train()
    n = len(Xt)
    for _ in range(epochs):
        order = torch.as_tensor(rng.permutation(n))
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict_net(model, X, channel_first):
    import torch

    Xt = torch.tensor(np.asarray(X, dtype=np.float32)).unsqueeze(1 if channel_first else -1)
    model.eval()
    with torch.no_grad():
        return model(Xt).squeeze(-1).numpy()
