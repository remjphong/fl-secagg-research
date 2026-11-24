
import numpy as np


def aggregate_fedavg(global_model, client_results):
    """
    Weighted FedAvg aggregation.

    client_results:
        List of (model_update, n_samples)
    """
    if not client_results:
        raise ValueError("No client updates received")

    total_samples = 0

    for update, n_samples in client_results:
        if n_samples <= 0:
            raise ValueError("Client sample count must be positive")

        if set(update.keys()) != set(global_model.keys()):
            raise ValueError("Model parameter keys do not match")

        for name in global_model:
            if update[name].shape != global_model[name].shape:
                raise ValueError(f"Shape mismatch: {name}")

        total_samples += n_samples

    average_update = {
        name: np.zeros_like(values, dtype=np.float64)
        for name, values in global_model.items()
    }

    for update, n_samples in client_results:
        weight = n_samples / total_samples

        for name in average_update:
            average_update[name] += weight * update[name]

    new_global_model = {
        name: global_model[name] + average_update[name]
        for name in global_model
    }

    return new_global_model
