import numpy as np


from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline

from sklearn.svm import SVC

from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.metrics import (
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
# Load
# =====================

classical=np.load(
    CLASSICAL_PATH
)

quantum=np.load(
    QUANTUM_PATH
)


Xc=classical["X"]

Xq=quantum["X"]

y=quantum["y"]



print(
    "Classical:",
    Xc.shape
)

print(
    "Quantum:",
    Xq.shape
)



# =====================
# Split
# =====================

Xc_train,Xc_test,Xq_train,Xq_test,y_train,y_test=train_test_split(
    Xc,
    Xq,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)



for k in [2,4,6,8,10,11]:

    print("================")
    print(
        "Top quantum features:",
        k
    )


    selector=SelectKBest(
        score_func=f_classif,
        k=k
    )


    Q_train=selector.fit_transform(
        Xq_train,
        y_train
    )


    Q_test=selector.transform(
        Xq_test
    )


    X_train=np.concatenate(
        [
            Xc_train,
            Q_train
        ],
        axis=1
    )


    X_test=np.concatenate(
        [
            Xc_test,
            Q_test
        ],
        axis=1
    )


    model=Pipeline(
        [
            (
                "scaler",
                StandardScaler()
            ),

            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=1,
                    gamma=0.05
                )
            )
        ]
    )


    model.fit(
        X_train,
        y_train
    )


    pred=model.predict(
        X_test
    )


    print(
        "Feature shape:",
        X_train.shape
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
