import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    f1_score,
    balanced_accuracy_score
)


DATA_PATH = "processed/multi_encoding_quantum_features.npz"


data=np.load(DATA_PATH)

X=data["X"]
y=data["y"]


print("Dataset:", X.shape)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


clf=LogisticRegression(
    max_iter=1000
)


clf.fit(
    X_train,
    y_train
)


pred=clf.predict(
    X_test
)


print("================")
print("Macro F1:")
print(
    f1_score(
        y_test,
        pred,
        average="macro"
    )
)


print("================")
print("Balanced Accuracy:")
print(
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
