"""Train an incremental classifier and report real development curves to Studio.

Run from the root with:
python -m rigorml studio run --name Digits --steps 48 -- python -m examples.studio.digits
"""

import json

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from ml_system.studio.runtime import emit


def train(epochs=48):
    # The digits loader specifies integer pixel values in [0, 16].
    x, y = load_digits(return_X_y=True)
    train_x, val_x, train_y, val_y = train_test_split(
        x / 16.0, y, test_size=0.25, stratify=y, random_state=181
    )
    classes = np.unique(train_y)
    model = MLPClassifier(hidden_layer_sizes=(128, 64), batch_size=64, random_state=181)
    for epoch in range(1, epochs + 1):
        model.partial_fit(train_x, train_y, classes=classes)
        train_p = model.predict_proba(train_x)
        val_p = model.predict_proba(val_x)
        loss = log_loss(val_y, val_p, labels=classes)
        accuracy = accuracy_score(val_y, classes[val_p.argmax(axis=1)])
        emit(epoch, "accuracy", accuracy, stage="Validation")
        emit(epoch, "log_loss", log_loss(train_y, train_p, labels=classes), stage="Train")
        emit(epoch, "log_loss", loss, stage="Validation")
    # These are descriptive validation results. No test set was opened.
    return dict(
        epochs=epochs, training=len(train_y), validation=len(val_y), log_loss=loss, accuracy=accuracy
    )


if __name__ == "__main__":
    print(json.dumps(train(), allow_nan=False))
