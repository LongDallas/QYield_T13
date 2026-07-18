import numpy as np


from sklearn.model_selection import train_test_split

from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    classification_report
)

from xgboost import XGBClassifier



CLASSICAL_PATH = (
    "processed/spatial_quantum_features.npz"
)

QUANTUM_PATH = (
    "processed/multi_encoding_quantum_features.npz"
)



# =====================
# Load data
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
# Split first
# =====================

Xc_train,Xc_test,Xq_train,Xq_test,y_train,y_test=train_test_split(
    Xc,
    Xq,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)



# =====================
# Select top 4 quantum features
# =====================

selector=SelectKBest(
    score_func=f_classif,
    k=4
)


Q_train=selector.fit_transform(
    Xq_train,
    y_train
)


Q_test=selector.transform(
    Xq_test
)



print(
    "Selected quantum:",
    Q_train.shape
)



# =====================
# Fusion
# =====================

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



print(
    "Hybrid:",
    X_train.shape
)



# =====================
# XGBoost
# =====================

model=XGBClassifier(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.05,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="multi:softmax",

    num_class=3,

    eval_metric="mlogloss",

    random_state=42

)



model.fit(
    X_train,
    y_train
)



pred=model.predict(
    X_test
)



print("================")

print(
    "Macro F1:"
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
