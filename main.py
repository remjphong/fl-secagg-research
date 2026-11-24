
import argparse
import csv
from pathlib import Path

import numpy as np

from data import load_dataset, partition_iid
from model import initialize_model, evaluate_accuracy
from client import train_local
from server import aggregate_fedavg
from attacks import sign_flip


def run_experiment(
    rounds=10,
    n_clients=10,
    local_epochs=1,
    learning_rate=0.1,
    seed=42,
    attack="none",
    malicious_ratio=0.2,
):
    if rounds < 1 or n_clients < 1 or local_epochs < 1:
        raise ValueError("Counts must be positive")

    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive")

    if attack not in ("none", "sign-flipping"):
        raise ValueError("Unsupported attack")

    if not 0 <= malicious_ratio <= 1:
        raise ValueError("Invalid malicious ratio")

    X_train, X_test, y_train, y_test = load_dataset(seed)

    partitions = partition_iid(
        len(X_train),
        n_clients=n_clients,
        seed=seed,
    )

    global_model = initialize_model(seed=seed)

    # Select malicious clients once for the entire experiment.
    malicious_count = (
        round(n_clients * malicious_ratio)
        if attack == "sign-flipping"
        else 0
    )

    rng = np.random.default_rng(seed + 2026)

    malicious_ids = set(
        rng.choice(
            n_clients,
            size=malicious_count,
            replace=False,
        ).tolist()
    )

    history = []

    print("=== EXPERIMENT CONFIGURATION ===")
    print("Attack:", attack)
    print("Clients:", n_clients)
    print("Malicious clients:", malicious_count)
    print("Seed:", seed)

    initial_accuracy = evaluate_accuracy(
        X_test, y_test, global_model
    )
    print(f"Initial accuracy: {initial_accuracy:.4f}")

    for round_id in range(1, rounds + 1):
        client_results = []

        for client_id, indices in enumerate(partitions):
            update, n_samples = train_local(
                global_model,
                X_train[indices],
                y_train[indices],
                local_epochs=local_epochs,
                learning_rate=learning_rate,
            )

            # Attack after local training, before aggregation.
            if client_id in malicious_ids:
                update = sign_flip(update)

            client_results.append((update, n_samples))

        global_model = aggregate_fedavg(
            global_model, client_results
        )

        accuracy = evaluate_accuracy(
            X_test, y_test, global_model
        )

        history.append({
            "round": round_id,
            "clean_accuracy": accuracy,
            "attack": attack,
            "malicious_clients": malicious_count,
            "n_clients": n_clients,
            "local_epochs": local_epochs,
            "learning_rate": learning_rate,
            "seed": seed,
        })

        print(
            f"Round {round_id:02d}/{rounds} | "
            f"Accuracy: {accuracy:.4f}"
        )

    filename = (
        "baseline.csv"
        if attack == "none"
        else "sign_flipping.csv"
    )

    output = Path("results") / filename
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys(),
        )
        writer.writeheader()
        writer.writerows(history)

    print(f"\nResults saved: {output}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--attack",
        choices=["none", "sign-flipping"],
        default="none",
    )
    parser.add_argument(
        "--malicious-ratio",
        type=float,
        default=0.2,
    )

    args = parser.parse_args()

    run_experiment(
        rounds=args.rounds,
        n_clients=args.clients,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        attack=args.attack,
        malicious_ratio=args.malicious_ratio,
    )
