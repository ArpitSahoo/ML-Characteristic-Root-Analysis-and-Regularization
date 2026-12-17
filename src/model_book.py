import numpy as np
import torch
from sklearn.linear_model import Ridge

def fit_ridge(X, y, alpha):
    """Ridge forecaster, book ch. 4, no bias, with instance normalization.

    Args:
        X: history windows, shape (N, L)
        y: future windows, shape (N, H)
        alpha: regularization strength

    Returns:
        W: weight matrix, shape (L, H)
    """
    window_mean = X.mean(axis=1, keepdims=True)

    ridge_model = Ridge(alpha=alpha, fit_intercept=False, solver="cholesky")
    ridge_model.fit(X - window_mean, y - window_mean)

    W = ridge_model.coef_.T
    return W

def fit_early_stopping(X, y, X_val, y_val, steps=5000, lr=5e-4, batch_size=128,
                       val_every=50, patience=20, seed=2021):
    """Linear forecaster trained with Adam and early stopping (book ch. 4, Early Stopping).

    Args:
        X: history windows, shape (N, L)
        y: future windows, shape (N, H)
        X_val: validation history windows, shape (N_val, L)
        y_val: validation future windows, shape (N_val, H)
        steps: maximum number of training steps
        lr: learning rate for Adam
        batch_size: number of training samples per step
        val_every: compute validation error every this many steps
        patience: stop training when the validation error has been above the minimum for this many checks

    Returns:
        W: weight matrix with the best validation error, shape (L, H).
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    L, H = X.shape[1], y.shape[1]

    # instance normalization, same as the other models
    window_mean = X.mean(axis=1, keepdims=True)
    Xn = torch.tensor(X - window_mean, dtype=torch.float32)
    yn = torch.tensor(y - window_mean, dtype=torch.float32)
    val_mean = X_val.mean(axis=1, keepdims=True)
    Xv = torch.tensor(X_val - val_mean, dtype=torch.float32)
    yv = torch.tensor(y_val - val_mean, dtype=torch.float32)

    bound = 1 / np.sqrt(L)
    W = torch.empty(L, H).uniform_(-bound, bound).requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr)

    best_valid_mse, bad_checks = float("inf"), 0
    for step in range(1, steps + 1):
        batch = torch.randint(0, len(Xn), (batch_size,), generator=gen)
        loss = ((yn[batch] - Xn[batch] @ W) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % val_every == 0:
            with torch.no_grad():
                val_error = ((Xv @ W - yv) ** 2).mean().item()
            if val_error < best_valid_mse:
                # keep a copy of the best model
                best_valid_mse, best_W, bad_checks = val_error, W.detach().numpy().copy(), 0
            else:
                # stop when the validation error has been above the minimum for some time
                bad_checks += 1
                if bad_checks >= patience:
                    break

    # roll back to the best model
    return best_W