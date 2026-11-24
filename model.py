
import numpy as np


def initialize_model(n_features=64, n_classes=10, seed=42):
    """Initialize parameters for Softmax Regression."""
    rng = np.random.default_rng(seed)

    return {
        "W": rng.normal(0, 0.01, (n_features, n_classes)),
        "b": np.zeros(n_classes, dtype=np.float64),
    }


def predict_proba(X, model):
    """Compute class probabilities using softmax."""
    logits = X @ model["W"] + model["b"]

    # Numerical stability
    logits = logits - np.max(logits, axis=1, keepdims=True)

    exp_logits = np.exp(logits)

    return exp_logits / np.sum(
        exp_logits, axis=1, keepdims=True
    )


def compute_loss(X, y, model):
    """Cross-entropy loss."""
    probabilities = predict_proba(X, model)

    correct_probabilities = probabilities[
        np.arange(len(y)), y
    ]

    return -np.mean(
        np.log(np.maximum(correct_probabilities, 1e-12))
    )


def compute_gradients(X, y, model):
    """Compute gradients of the cross-entropy loss."""
    n_samples = len(y)

    probabilities = predict_proba(X, model)

    probabilities[np.arange(n_samples), y] -= 1

    grad_W = X.T @ probabilities / n_samples
    grad_b = np.mean(probabilities, axis=0)

    return {
        "W": grad_W,
        "b": grad_b,
    }


def train_step(X, y, model, learning_rate=0.1):
    """Perform one full-batch gradient descent step."""
    gradients = compute_gradients(X, y, model)

    model["W"] -= learning_rate * gradients["W"]
    model["b"] -= learning_rate * gradients["b"]


def evaluate_accuracy(X, y, model):
    """Measure classification accuracy."""
    probabilities = predict_proba(X, model)
    predictions = np.argmax(probabilities, axis=1)

    return float(np.mean(predictions == y))
