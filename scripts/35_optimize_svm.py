import numpy as np


from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.svm import SVC

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    classification_report
)



CLASSICAL_PATH = (
    "processed/spatial_quantum_features.npz"
)

QUANTUM_PATH = (
    "processed/multi_encoding_quantum_features.npz"
)



# Load

classical=np.load(
    CLASSICAL_PATH
)

quantum=np.load(
    QUANTUM_PATH
)


Xc=classical["X"]

Xq=quantum["X"]

y=quantum["y"]



X=np.concatenate(
    [
        Xc,
        Xq
    ],
    axis=1
)


print(
    "Hybrid:",
    X.shape
)



X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)



model=SVC(
    kernel="rbf"
)



params={

"C":[0.1,1,10,50,100],

"gamma":[
    "scale",
    0.001,
    0.01,
    0.1
]

}



grid=GridSearchCV(
    model,
    params,
    scoring="f1_macro",
    cv=3,
    n_jobs=-1
)



grid.fit(
    X_train,
    y_train
)



print("================")
print(
    "Best parameters:"
)

print(
    grid.best_params_
)


print(
    "CV score:"
)

print(
    grid.best_score_
)



best=grid.best_estimator_



pred=best.predict(
    X_test
)



print("================")

print(
    "TEST Macro F1:"
)

print(
    f1_score(
        y_test,
        pred,
        average="macro"
    )
)



print(
    "Balanced Accuracy:"
)

print(
    balanced_accuracy_score(
        y_test,
        pred
    )
)



print(
    classification_report(
        y_test,
        pred
    )
)
