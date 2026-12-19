import numpy as np


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape or y_true.size == 0 or y_pred.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays with the same shape.")

    n = y_true.size
    c = (y_true - y_pred) ** 2
    rmse_res = np.sqrt(np.sum(c / n))
    return round(float(rmse_res), 3)