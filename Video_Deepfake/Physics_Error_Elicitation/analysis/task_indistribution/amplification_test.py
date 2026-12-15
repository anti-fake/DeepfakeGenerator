"""Frechet distance used for FVD. Trimmed for release to fd() only, unchanged."""
import numpy as np


def fd(X, Y):
    """Frechet distance between Gaussian fits of the rows of X and Y (exact, low rank)."""
    mx, my = X.mean(0), Y.mean(0)
    A = (X - mx) / np.sqrt(len(X) - 1)
    B = (Y - my) / np.sqrt(len(Y) - 1)
    nuc = np.linalg.svd(A @ B.T, compute_uv=False).sum()
    return float(((mx - my) ** 2).sum() + (A * A).sum() + (B * B).sum() - 2 * nuc)
