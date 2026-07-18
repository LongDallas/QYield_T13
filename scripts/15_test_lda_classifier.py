import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    classification_report
)


data = np.load(
    "processed/quantum_input_features.npz"
)

X = data["X"]
y = data["y"]


model = LogisticRegression(
    max_iter=1000
)


model.fit(
    X,
    y
)


prediction = model.predict(
    X
)


print(
    "Macro F1:",
    f1_score(
        y,
        prediction,
        average="macro"
    )
)


print(
    "Balanced Accuracy:",
    balanced_accuracy_score(
        y,
        prediction
    )
)


print(
    classification_report(
        y,
        prediction
    )
)
