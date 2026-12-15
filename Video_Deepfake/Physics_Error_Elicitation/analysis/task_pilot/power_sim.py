"""Source-cluster bootstrap helpers used by analyze.py calibrate. Trimmed for release to these two functions,
unchanged (the pre-registration power simulation itself is not included)."""
import numpy as np


def boot_weights(rng, n_src, B):
    """Source-cluster bootstrap: multiplicity of each source in each of B resamples."""
    idx = rng.integers(0, n_src, size=(B, n_src))
    W = np.zeros((B, n_src))
    np.add.at(W, (np.repeat(np.arange(B), n_src), idx.ravel()), 1)
    return W


def within_model_auc(y, x, src, model, W=None):
    """Pooled within-model AUC (ties 0.5). W (B x n_src) gives bootstrap AUCs; None gives the point estimate."""
    num = 0.0 if W is None else np.zeros(len(W))
    den = 0.0 if W is None else np.zeros(len(W))
    for m in np.unique(model):
        pos = (model == m) & y
        neg = (model == m) & ~y
        if not pos.any() or not neg.any():
            continue
        K = (x[pos][:, None] > x[neg][None, :]) + 0.5 * (x[pos][:, None] == x[neg][None, :])
        if W is None:
            num += K.sum()
            den += K.size
        else:
            wp, wn = W[:, src[pos]], W[:, src[neg]]
            num = num + ((wp @ K) * wn).sum(1)
            den = den + wp.sum(1) * wn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den
