import numpy as np

def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    m, n = X.shape
    w = np.zeros((n, 1))
    y = y.reshape(-1, 1)
    
    # Main training loop
    for i in range(iterations):
        predictions = X @ w
        error = predictions - y
        gradient = (1 / m) * (X.T @ error)
        w = w - alpha * gradient
        
    # Flatten the weights back out to a 1D array if needed, or return as is
    return w.flatten()