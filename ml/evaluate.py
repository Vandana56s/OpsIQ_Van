
import numpy as np


def calculate_metrics(y_true, y_pred):

    """Calculate demand forecasting metrics."""

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float
    )

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "Actual and predicted shapes differ."
        )

    if y_true.ndim != 1 or y_true.size == 0:
        raise ValueError(
            "Expected non-empty 1D arrays."
        )

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(y_pred).all()
    ):
        raise ValueError(
            "Non-finite values detected."
        )

    errors = y_pred - y_true

    absolute_errors = np.abs(errors)

    mae = np.mean(absolute_errors)

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    nonzero_mask = y_true != 0

    mape = (
        np.mean(
            absolute_errors[nonzero_mask]
            / np.abs(y_true[nonzero_mask])
        ) * 100
        if nonzero_mask.any()
        else None
    )

    total_actual = np.abs(y_true).sum()

    wape = (
        absolute_errors.sum()
        / total_actual * 100
        if total_actual > 0
        else None
    )

    bias = np.mean(errors)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": (
            float(mape)
            if mape is not None
            else None
        ),
        "wape": (
            float(wape)
            if wape is not None
            else None
        ),
        "bias": float(bias)
    }
