import numpy as np


from sklearn.model_selection import train_test_split


from sklearn.linear_model import LogisticRegression

from sklearn.svm import SVC

from sklearn.ensemble import RandomForestClassifier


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



# =====================
# Load
# =====================

classical=np.load(
    CLASSICAL_PATH
)

quantum=np.load(
    QUANTUM_PATH
)


X_classical=classical["X"]

X_quantum=quantum["X"]

y=quantum["y"]



X=np.concatenate(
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
# Split
# =====================

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)



models={

"Logistic":
LogisticRegression(
    max_iter=1000
),


"SVM-RBF":
SVC(
    kernel="rbf"
),


"RandomForest":
RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

}



# =====================
# Benchmark
# =====================

for name,model in models.items():


    print("================")
    print(name)


    model.fit(
        X_train,
        y_train
    )


    pred=model.predict(
        X_test
    )


    print(
        "Macro F1:",
        f1_score(
            y_test,
            pred,
            average="macro"
        )
    )


    print(
        "Balanced Accuracy:",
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
