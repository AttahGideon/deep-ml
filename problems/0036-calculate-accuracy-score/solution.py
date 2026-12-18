import numpy as np

def accuracy_score(y_true, y_pred):
    y_t, y_p = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_t == y_p))