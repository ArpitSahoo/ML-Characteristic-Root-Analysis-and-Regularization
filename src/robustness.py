import numpy as np
from src.data import make_windows
from src.model import fit_linear, fit_root_purge, predict, output_directions, reduce_rank
from src.metrics import mse, mae


def add_noise(series, sigma, seed):
    """Add Gaussian noise with standard deviation sigma to a (normalized) series."""
    
    # numpy's random generator, fixed by the seed so the noise is the same every run
    rng = np.random.default_rng(seed) 
    return series + rng.normal(0, sigma, series.shape).astype(series.dtype) 


def run_all_models(train, val, test, L, H, seeds, lam=0.5):
    """Fit Linear, RRR and Root Purge on one setting and return test (MSE, MAE) for each seed.

    Linear and RRR are closed form (the same for every seed), so they are fitted once.
    Root Purge is trained once per seed.

    Returns:
        list with one dict per seed: {"Linear": (mse, mae), "RRR": (mse, mae), "Root Purge": (mse, mae)}.
    """

    # Cut train, validation and test into windows
    X_tr, y_tr = make_windows(train, L, H)
    X_va, y_va = make_windows(val, L, H)
    X_te, y_te = make_windows(test, L, H)
    out = {} # Empty dictionary to store the results

    # Plain linear
    W = fit_linear(X_tr, y_tr) # Training a plain linear model on the training window
    p = predict(X_te, W)
    out["Linear"] = (mse(p, y_te), mae(p, y_te)) # Compare the predictions with the truth

    # RRR, rank chosen on validation (same grid as the main notebook)
    Vt = output_directions(X_tr, W) # Find the models strongest output directions
    ranks = list(range(6, H + 1, 6))

    # Compute the validation MSE for each rank and pick the best one
    val_mses = [mse(predict(X_va, reduce_rank(W, Vt, r)), y_va) for r in ranks]
    W_rrr = reduce_rank(W, Vt, ranks[int(np.argmin(val_mses))])
    p = predict(X_te, W_rrr)
    out["RRR"] = (mse(p, y_te), mae(p, y_te))

    # Root Purge with a fixed lambda (0.5 was best in the main notebook), one run per seed
    results = []
    for seed in seeds:
        W_rp, _ = fit_root_purge(X_tr, y_tr, X_va, y_va, lam, seed=seed)
        p = predict(X_te, W_rp)
        results.append({**out, "Root Purge": (mse(p, y_te), mae(p, y_te))})
    return results