import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    x = np.asarray(data, dtype=float)
    x_mu = np.mean(x, axis=0)
    std = np.std(x, axis=0, ddof=0)
    d_min = np.min(x, axis=0)
    d_max = np.max(x, axis=0)

    standardized_data = (x - x_mu) / std
    normalized_data = (x - d_min) / (d_max - d_min)

    return np.round(standardized_data, 4), np.round(normalized_data, 4)