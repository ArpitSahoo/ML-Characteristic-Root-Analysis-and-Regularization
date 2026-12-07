import numpy as np
from sklearn.linear_model import LinearRegression
import torch

def fit_linear(X, y):
    """Fit a plain linear forecaster with least squares (no bias), using instance normalization.

    Args:
        X: history windows, shape (N, L).
        y: future windows, shape (N, H).

    Returns:
        W: weight matrix, shape (L, H).
    """
    window_mean = X.mean(axis=1, keepdims=True)

    linear_model = LinearRegression(fit_intercept=False)
    linear_model.fit(X - window_mean, y - window_mean)

    W = linear_model.coef_.T
    return W

def output_directions(X, W):
    """Directions of the fitted forecasts, strongest first (steps 2-3 of Algorithm 1).

    Args:
        X: history windows, shape (N, L).
        W: least squares weights from fit_linear, shape (L, H).

    Returns:
        Vt: shape (H, H), row i is the i-th strongest output direction.
    """
    window_mean = X.mean(axis=1, keepdims=True)

    # fitted values in the same normalized space that fit_linear was trained in
    y_pred = (X - window_mean) @ W

    # SVD of the fitted values (not of W), full_matrices=False avoids an N x N matrix
    _, _, Vt = np.linalg.svd(y_pred, full_matrices=False)
    return Vt


def reduce_rank(W, Vt, p):
    """Keep only the top p output directions of W (step 4 of Algorithm 1).

    Args:
        W: least squares weights, shape (L, H).
        Vt: output directions from output_directions, shape (H, H).
        p: rank to keep, 1 <= p <= H.

    Returns:
        W_rrr: weight matrix of rank p, shape (L, H).
    """
    V_rank = Vt[:p].T  # (H, p)
    return W @ V_rank @ V_rank.T


def fit_rrr(X, y, p):
    """Fit a Reduced-Rank Regression forecaster (Algorithm 1 in the paper).

    Args:
        X: history windows, shape (N, L).
        y: future windows, shape (N, H).
        p: rank to keep, 1 <= p <= H.

    Returns:
        W: weight matrix of rank p, shape (L, H).
    """
    W = fit_linear(X, y)
    Vt = output_directions(X, W)
    return reduce_rank(W, Vt, p)

def predict(X, W):
    """Forecast the next H values for each history window.

    Args:
        X: history windows, shape (N, L).
        W: weight matrix from fit_linear, shape (L, H).

    Returns:
        y_pred: predictions, shape (N, H).
    """
    window_mean = X.mean(axis=1, keepdims=True)

    y_pred = (X - window_mean) @ W + window_mean
    return y_pred

def place_residual(res, L, generator=None):
    """Make the residual as long as the input window, so it can be fed back into the model.

    Args:
        res: residuals (truth - prediction), tensor of shape (B, H).
        L: lookback, the input length the model expects.
        generator: optional torch.Generator for reproducible random offsets.

    Returns:
        tensor of shape (B, L).
    """
    

    B, H = res.shape
    if H >= L:
        return res[:, :L]

    # random start position for each row, then copy the residual into a row of zeros
    offset = torch.randint(0, L - H + 1, (B, 1), generator=generator)
    idx = offset + torch.arange(H)
    out = torch.zeros(B, L, dtype=res.dtype)
    return out.scatter(1, idx, res)


def fit_root_purge(X, y, X_val, y_val, lam, steps=5000, lr=5e-4, batch_size=128,
                   val_every=50, seed=2021): #
    """Train a linear forecaster with the Root Purge loss (Eq. 3 in the paper), time domain.
    This code is inspired by the https://github.com/Wangzzzzzzzz/RootPurge with some modifications 
    for this use case and to make it more readable.

    Args:
        X, y: training windows, shapes (N, L) and (N, H).
        X_val, y_val: validation windows, used to pick the best W during training.
        lam: lambda, weight of the purge term (0 = plain linear model trained with Adam).

    Returns:
        W: weight matrix, shape (L, H).
        history: list of (step, validation MSE).
    """

    #set random seeds for reproducibility
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)


    L, H = X.shape[1], y.shape[1]
    scale = max(L / H, 1.0)    # footnote 3: scale lambda by L/H when the residual is padded

    # instance normalization: subtract each window's mean from input and target
    window_mean = X.mean(axis=1, keepdims=True)
    Xn = torch.tensor(X - window_mean, dtype=torch.float32) # torch does automatic nudging
    yn = torch.tensor(y - window_mean, dtype=torch.float32)

    # W starts small and random (same as torch.nn.Linear)
    bound = 1 / np.sqrt(L)
    W = torch.empty(L, H).uniform_(-bound, bound).requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr)

    # training loop, keep the best W on the validation set
    best_val, best_W, history = np.inf, None, [] # keep track of the best validation loss and corresponding weights
    for step in range(1, steps + 1):
        batch = torch.randint(0, len(Xn), (batch_size,), generator=gen)
        xb, yb = Xn[batch], yn[batch]

        # part 1, root seeking: predict the future well
        pred = xb @ W
        loss_fit = ((yb - pred) ** 2).mean()

        # part 2, root purging: the leftover error (mostly noise) should give ~0 output
        res = place_residual((yb - pred).detach(), L, gen)
        loss_purge = ((res @ W) ** 2).mean()

        loss = loss_fit + lam * scale * loss_purge
        opt.zero_grad()
        loss.backward()
        opt.step()

        # check validation, keep the best W
        if step % val_every == 0:
            W_np = W.detach().numpy().copy()
            val_mse = np.mean((predict(X_val, W_np) - y_val) ** 2)
            history.append((step, val_mse))
            if val_mse <= best_val:
                best_val, best_W = val_mse, W_np

    return best_W, history

def characteristic_roots(W):
    """Characteristic roots of the one-step-ahead forecast (first column of W).

    Args:
        W: weight matrix, shape (L, H), rows ordered oldest -> newest input.

    Returns:
        roots: complex array of length L.
    """

    a = W[:, 0].astype(np.float64)
    b = a + (1 - a.sum()) / len(a) # effective weights with the mean added back
    coeffs = np.concatenate([[1.0], -b[::-1]])  # r^L - b_{L-1} r^{L-1} - ... - b_0
    return np.roots(coeffs)