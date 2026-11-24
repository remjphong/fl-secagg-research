
import numpy as np


def sign_flip(update):
    """Negate every tensor in a model update."""
    return {
        name: -np.asarray(values).copy()
        for name, values in update.items()
    }
