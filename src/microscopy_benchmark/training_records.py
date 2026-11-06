"""Describe sparse validation monitoring in pinned Cellpose 4.2.1.1 training."""

import math


def format_losses(train_values, validation_values) -> dict:
    training = [float(value) for value in train_values]
    raw = [float(value) for value in validation_values]
    if len(training) != len(raw) or not all(math.isfinite(v) for v in training + raw):
        raise ValueError("requires equal finite train/validation loss arrays")
    epochs = [i for i in range(len(raw)) if i == 5 or i % 10 == 0]
    evaluated = set(epochs)
    return {
        "train": training,
        "validation": [v if i in evaluated else None for i, v in enumerate(raw)],
        "validation_evaluated_epochs": epochs,
        "validation_raw": raw,
        "note": "Cellpose 4.2.1.1 evaluates validation only at epoch 5 and multiples of 10; "
                "other raw entries are unmeasured placeholders, not zero loss.",
    }
