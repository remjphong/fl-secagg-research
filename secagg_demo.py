"""Toy pairwise masking to test FedAvg equivalence; NOT cryptographically secure."""

import numpy as np

from client import train_local
from data import load_dataset, partition_iid
from model import initialize_model
from server import aggregate_fedavg


def masked_weighted_average(client_results, seed=42):
    """Only for an all-clients-present arithmetic simulation."""
    if not client_results:
        raise ValueError("No client updates")

    total_samples = sum(n for _, n in client_results)
    if total_samples <= 0:
        raise ValueError("Invalid sample count")

    names = tuple(client_results[0][0].keys())
    masked = [
        {name: n * np.array(update[name], dtype=float, copy=True)
         for name in names}
        for update, n in client_results
    ]

    rng = np.random.default_rng(seed)
    for i in range(len(masked)):
        for j in range(i + 1, len(masked)):
            for name in names:
                pair_mask = rng.normal(size=masked[i][name].shape)
                masked[i][name] += pair_mask
                masked[j][name] -= pair_mask

    return {
        name: sum(m[name] for m in masked) / total_samples
        for name in names
    }


if __name__ == "__main__":
    X, _, y, _ = load_dataset(seed=42)
    partitions = partition_iid(len(X), n_clients=10, seed=42)
    global_model = initialize_model(seed=42)
    results = [
        train_local(global_model, X[idx], y[idx])
        for idx in partitions
    ]

    plain_new_model = aggregate_fedavg(global_model, results)
    masked_mean_delta = masked_weighted_average(results)

    for name in global_model:
        plain_mean_delta = plain_new_model[name] - global_model[name]
        np.testing.assert_allclose(
            masked_mean_delta[name], plain_mean_delta,
            atol=1e-12, rtol=1e-12,
        )

    print("MASKED FEDAVG EQUIVALENCE: PASS")
    print("NOTE: toy masking, not a secure cryptographic protocol")
