import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    f1_score,
    balanced_accuracy_score
)


CLASSICAL_PATH = (
    "processed/spatial_quantum_features.npz"
)

QUANTUM_PATH = (
    "processed/multi_encoding_quantum_features.npz"
)


# =====================
# Load data
# =====================

classical = np.load(
    CLASSICAL_PATH
)

quantum = np.load(
    QUANTUM_PATH
)


X_classical = classical["X"]

X_quantum = quantum["X"]

y = quantum["y"]


print(
    "Classical:",
    X_classical.shape
)

print(
    "Quantum:",
    X_quantum.shape
)


# =====================
# Feature fusion
# =====================

X = np.concatenate(
    [
        X_classical,
        X_quantum
    ],
    axis=1
)


print(
    "Hybrid:",
    X.shape
)



# =====================
# Train/test split
# =====================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)



clf = LogisticRegression(
    max_iter=1000
)


clf.fit(
    X_train,
    y_train
)


pred = clf.predict(
    X_test
)



print("================")
print(
    "Macro F1:",
    f1_score(
        y_test,
        pred,
        average="macro"
    )
)


print("================")

print(
    "Balanced Accuracy:",
    balanced_accuracy_score(
        y_test,
        pred
    )
)


print("================")

print(
    classification_report(
        y_test,
        pred
    )
)

