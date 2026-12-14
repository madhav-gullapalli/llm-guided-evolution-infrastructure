import numpy as np
from scipy.stats import kendalltau


def safe_kendalltau(y_true, y_pred):
    """Return Kendall tau, or NaN when the ranking correlation is undefined."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.size != y_pred.size:
        raise ValueError(
            "Kendall tau inputs must have equal lengths: "
            f"{y_true.size} != {y_pred.size}"
        )

    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[finite]
    y_pred = y_pred[finite]
    if y_true.size < 2 or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return float("nan")

    tau = kendalltau(y_true, y_pred)[0]
    return float(tau) if np.isfinite(tau) else float("nan")
