"""Small 1D CNN forecaster (task B).

Book: Géron, Hands-On Machine Learning with Scikit-Learn and PyTorch, ch. 13,
"Using 1D convolutional layers to process sequences" (strided Conv1d shortens the
sequence) and "Forecasting Several Time Steps Ahead" (predict all H values at once).
Early stopping with patience: ch. 4, "Early Stopping".
WaveNet-style variant (ablation): ch. 13, "WaveNet" (causal, dilated Conv1d, kernel 2).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    """Conv1d that pads only on the left, so an output never sees later time steps (book, ch. 13)."""

    def forward(self, X):
        padding = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(X, (padding, 0)))


class SmallCNN(nn.Module):
    """Channel-independent 1D CNN: one input window of length L -> H future values.

    Blocks of Conv1d(stride 2) + ReLU halve the sequence each time
    (720 -> 360 -> 180 -> 90), then one linear layer maps all features to H outputs.

    Args:
        L: lookback window length.
        H: forecast horizon.
        channels: number of filters (kernels) in each conv layer.
        kernel: kernel size, larger than the stride (2) so no time step is skipped.
        n_blocks: number of conv blocks.
        norm: instance normalization (subtract the window mean, add it back at the end).
        dilated: WaveNet-style ablation instead of strided blocks: causal Conv1d layers with
            kernel 2 and dilation 1, 2, 4, ..., 512 (receptive field 1024 >= L), and the
            linear layer reads the features of the last time step. kernel and n_blocks are ignored.
    """

    def __init__(self, L, H, channels=32, kernel=5, n_blocks=3, norm=True, dilated=False):
        super().__init__()
        self.norm, self.dilated = norm, dilated
        layers, in_ch = [], 1
        if dilated:
            for d in [2 ** i for i in range(10)]:          # 1, 2, 4, ..., 512
                layers += [CausalConv1d(in_ch, channels, kernel_size=2, dilation=d), nn.ReLU()]
                in_ch = channels
        else:
            for _ in range(n_blocks):
                layers += [nn.Conv1d(in_ch, channels, kernel_size=kernel, stride=2,
                                     padding=kernel // 2),
                           nn.ReLU()]
                in_ch = channels
        self.convs = nn.Sequential(*layers)
        if dilated:
            n_features = channels                           # features of the last time step
        else:
            with torch.no_grad():  # length after the conv blocks, e.g. 90 for L=720
                n_features = self.convs(torch.zeros(1, 1, L)).numel()
        self.head = nn.Linear(n_features, H)

    def forward(self, x):
        # x: (batch, L)
        if self.norm:
            mean = x.mean(dim=1, keepdim=True)
            x = x - mean
        z = self.convs(x.unsqueeze(1))      # (batch, 1, L) -> (batch, channels, L / 2**n_blocks)
        z = z[:, :, -1] if self.dilated else z.flatten(1)
        out = self.head(z)                  # (batch, H)
        if self.norm:
            out = out + mean
        return out


def make_windows_f32(series, L, H):
    """Same windows and order as make_windows (channel-major), but float32 and built
    one channel at a time, so Weather (21 channels) needs about half the memory.

    Args:
        series: array of shape (T, C).
    Returns:
        X: (n * C, L) and y: (n * C, H), float32, with n = T - L - H + 1.
    """
    T, C = series.shape
    n = T - L - H + 1
    X = np.empty((n * C, L), dtype=np.float32)
    y = np.empty((n * C, H), dtype=np.float32)
    for c in range(C):
        w = np.lib.stride_tricks.sliding_window_view(series[:, c], L + H)   # a view, no copy
        X[c * n:(c + 1) * n] = w[:, :L]
        y[c * n:(c + 1) * n] = w[:, L:]
    return X, y


def predict_cnn(model, X, batch_size=4096):
    """Forecasts for windows X, shape (N, L) -> (N, H), as a numpy array."""
    device = next(model.parameters()).device
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds)


def fit_cnn(X, y, X_val, y_val, seed=2021, lr=1e-3, kernel=5, channels=32, n_blocks=3,
            norm=True, dilated=False, steps=5000, batch_size=256, val_every=100, patience=10,
            max_val=20000):
    """Train SmallCNN with Adam and early stopping on the validation MSE.

    Args:
        X, y: training windows, shapes (N, L) and (N, H), all channels stacked.
        X_val, y_val: validation windows.
        seed: seeds the weights, the mini-batches and the validation subset.
        lr, kernel, channels, n_blocks, norm, dilated: model and optimizer settings.
        steps: maximum number of training steps.
        val_every: check validation every this many steps.
        patience: stop after this many checks without a new best validation MSE
            (None = always run all steps, used for the no-early-stopping ablation).
        max_val: validate on a fixed random subset of at most this many windows.

    Returns:
        model: SmallCNN with the best validation weights loaded.
        history: list of (step, validation MSE).
        last_state: weights at the last step that was run.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    L, H = X.shape[1], y.shape[1]
    model = SmallCNN(L, H, channels=channels, kernel=kernel, n_blocks=n_blocks,
                     norm=norm, dilated=dilated).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # training windows stay as they are (no full copy, Weather is large);
    # each mini-batch is converted to float32 and moved to the device

    # fixed validation subset (Weather has hundreds of thousands of windows)
    if len(X_val) > max_val:
        idx = np.random.default_rng(seed).choice(len(X_val), max_val, replace=False)
        X_val, y_val = X_val[idx], y_val[idx]

    best_val, best_state, history, checks_since_best = np.inf, None, [], 0
    for step in range(1, steps + 1):
        model.train()
        batch = torch.randint(0, len(X), (batch_size,), generator=gen).numpy()
        xb = torch.as_tensor(X[batch], dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[batch], dtype=torch.float32, device=device)

        loss = loss_fn(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % val_every == 0:
            val_mse = float(np.mean((predict_cnn(model, X_val) - y_val) ** 2))
            history.append((step, val_mse))
            if val_mse < best_val:
                best_val, checks_since_best = val_mse, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                checks_since_best += 1
                if patience is not None and checks_since_best >= patience:   # book: stop once it stays above the minimum
                    break

    last_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)   # book: roll back to the best weights
    return model, history, last_state
