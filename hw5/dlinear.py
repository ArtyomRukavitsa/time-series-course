import torch
from torch import nn
from torch.nn import functional as F


class DLinear(nn.Module):
    def __init__(self, context, horizon, kernel):
        super().__init__()
        self.kernel = kernel
        self.smooth_head = nn.Linear(context, horizon, bias=False)
        self.remainder_head = nn.Linear(context, horizon, bias=False)
        nn.init.constant_(self.smooth_head.weight, 1 / context)
        nn.init.constant_(self.remainder_head.weight, 1 / context)

    def components(self, x):
        pad = self.kernel // 2
        padded = F.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        smooth = F.avg_pool1d(padded, self.kernel, stride=1).squeeze(1)
        return self.smooth_head(smooth), self.remainder_head(x - smooth)

    def forward(self, x, return_parts=False):
        smooth, remainder = self.components(x)
        forecast = smooth + remainder
        if return_parts:
            return forecast, smooth, remainder
        return forecast


def fit_dlinear(train, kernel, config):
    torch.manual_seed(config["seed"])
    context, horizon = config["context"], config["horizon"]
    model = DLinear(context, horizon, kernel)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    sales = torch.tensor(train.to_numpy().T, dtype=torch.float32)
    days_to_friday = (4 - train.index[context].dayofweek) % 7
    windows = sales[:, days_to_friday:].unfold(1, context + horizon, 7)
    n_items, n_windows, _ = windows.shape

    for _ in range(config["epochs"]):
        order = torch.randperm(n_items * n_windows)
        for ids in order.split(config["batch_size"]):
            items = ids // n_windows
            starts = ids % n_windows
            batch = windows[items, starts]
            x, y = batch[:, :context], batch[:, context:]
            scale = x.mean(dim=1, keepdim=True).clamp_min(1)
            loss = F.l1_loss(model(x / scale), y / scale)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict_parts(model, history, config):
    model.eval()
    x = torch.tensor(history.tail(config["context"]).to_numpy().T, dtype=torch.float32)
    scale = x.mean(dim=1, keepdim=True).clamp_min(1)
    forecast, smooth, remainder = model(x / scale, return_parts=True)
    forecast = (forecast * scale).clamp_min(0)
    smooth = smooth * scale
    remainder = remainder * scale
    adjustment = (-(smooth + remainder)).clamp_min(0)
    return (
        forecast.T.numpy(),
        smooth.T.numpy(),
        remainder.T.numpy(),
        adjustment.T.numpy(),
    )
