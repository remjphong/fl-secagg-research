
import numpy as np

from model import train_step


def train_local(
    global_model,
    X,
    y,
    local_epochs=1,
    learning_rate=0.1,
):
    """Train locally and return the model update."""
    if len(X) == 0 or len(X) != len(y):
        raise ValueError("Invalid local dataset")

    if local_epochs < 1:
        raise ValueError("local_epochs must be >= 1")

    # Copy global parameters to avoid modifying them.
    local_model = {
        name: values.copy()
        for name, values in global_model.items()
    }

    # Local training
    for _ in range(local_epochs):
        train_step(
            X,
            y,
            local_model,
            learning_rate=learning_rate,
        )

    # Delta_i = theta_i - theta_global
    update = {
        name: local_model[name] - global_model[name]
        for name in global_model
    }

    return update, len(y)
