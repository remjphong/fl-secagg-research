
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dataset(seed=42):
    """Load Digits and create a leakage-free train/test split."""
    digits = load_digits()

    X = digits.data.astype(np.float64)
    y = digits.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def partition_iid(n_samples, n_clients=10, seed=42):
    """Return disjoint, shuffled training indices for each client."""
    if not 1 <= n_clients <= n_samples:
        raise ValueError("Invalid number of clients")

    rng = np.random.default_rng(seed)
    shuffled_indices = rng.permutation(n_samples)

    return np.array_split(shuffled_indices, n_clients)
