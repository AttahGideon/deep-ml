import numpy as np


def train_logreg(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    iterations: int,
) -> tuple[list[float], list[float]]:
    n, d = X.shape
    X_bias = np.hstack([np.ones((n, 1)), X])
    theta = np.zeros(d + 1)
    losses = []

    for _ in range(iterations):
        z = X_bias @ theta
        preds = 1.0 / (1.0 + np.exp(-z))

        eps = 1e-15
        preds_clipped = np.clip(preds, eps, 1.0 - eps)
        loss = -np.sum(
            y * np.log(preds_clipped) + (1.0 - y) * np.log(1.0 - preds_clipped)
        )
        losses.append(round(float(loss), 4))

        grad = X_bias.T @ (preds - y)
        theta = theta - learning_rate * grad

    coefficients = [round(float(val), 4) for val in theta]
    return coefficients, losses