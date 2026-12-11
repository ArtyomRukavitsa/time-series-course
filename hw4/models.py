import numpy as np
import torch
from torch import nn

QUANTILES = (0.1, 0.5, 0.9)


def seasonal_naive(history, horizon):
    values = history.to_numpy()
    week = values[-7:]
    forecast = []
    for start in range(0, horizon, 7):
        lag = start + 7
        errors = values[lag:] - values[:-lag]
        low, high = np.quantile(errors, [0.1, 0.9], axis=0)
        p50 = week[: min(7, horizon - start)]
        p10 = np.maximum(0, p50 + np.minimum(low, 0))
        p90 = p50 + np.maximum(high, 0)
        forecast.append(np.stack([p10, p50, p90], axis=-1))
    return np.concatenate(forecast).round().astype(int)


class QuantileGRU(nn.Module):
    def __init__(self, hidden_size, horizon):
        super().__init__()
        self.gru = nn.GRU(7, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, horizon * 3)

    def forward(self, history):
        weeks = history.reshape(len(history), -1, 7)
        _, state = self.gru(torch.log1p(weeks))
        quantiles = self.head(state[-1]).reshape(len(history), -1, 3)
        return quantiles.sort(dim=-1).values


def fit_gru(train, context, config):
    torch.manual_seed(config["seed"])
    horizon = config["horizon"]
    model = QuantileGRU(config["hidden_size"], horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    levels = torch.tensor(QUANTILES)
    sales = torch.tensor(train.to_numpy().T, dtype=torch.float32)
    window = context + horizon
    offset = (sales.shape[1] - window) % 7
    windows = sales[:, offset:].unfold(1, window, 7)
    n_items, n_windows, _ = windows.shape
    for _ in range(config["epochs"]):
        order = torch.randperm(n_items * n_windows)
        for ids in order.split(config["batch_size"]):
            batch = windows[ids // n_windows, ids % n_windows]
            x, y = batch[:, :context], batch[:, context:]
            scale = x.mean(dim=1, keepdim=True).clamp_min(1)
            pred = model(x / scale)
            error = (y / scale).unsqueeze(-1) - pred
            loss = torch.maximum(levels * error, (levels - 1) * error).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict_gru(model, history, context):
    model.eval()
    x = torch.tensor(history.iloc[-context:].to_numpy().T, dtype=torch.float32)
    scale = x.mean(dim=1, keepdim=True).clamp_min(1)
    pred = model(x / scale).clamp_min(0) * scale.unsqueeze(-1)
    return pred.numpy().transpose(1, 0, 2).round().astype(int)
