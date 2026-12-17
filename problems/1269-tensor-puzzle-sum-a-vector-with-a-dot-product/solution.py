import numpy as np

def vector_sum(a: np.ndarray):
    """Sum elements of 1-D array a without np.sum / loops."""
    # Your code here
    x = np.arange(len(a))
    ones = (x * 0.) + 1.

    return np.dot(a, ones)
    pass
