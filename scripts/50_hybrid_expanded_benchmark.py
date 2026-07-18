import numpy as np

from sklearn.svm import SVC

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score
)


CLASSICAL_PATH = (
    "processed/quantum_input_4d.npz"
)

QUANTUM_PATH = (
    "processed/quantum_expanded_features.npz"
)


# ==========================
# Load data
# ==========================

classical=np.load(
    CLASSICAL_PATH
)

quantum=np.load(
    QUANTUM_PATH
)


X_classical=classical["X"]

X_quantum=quantum["X"]

y=classical["y"]


print(
    "Classical:",
    X_classical.shape
)

print(
    "Quantum expanded:",
    X_quantum.shape
)



# ==========================
# Few shot split
# ==========================

def fewshot_split(
    y,
    n_per_class
):

    np.random.seed(42)

    train=[]


    for c in [0,1,2]:

        idx=np.where(
            y==c
        )[0]


        selected=np.random.choice(
            idx,
            n_per_class,
            replace=False
        )

        train.extend(
            selected
        )


    train=np.array(train)


    test=np.array(
        [
            i for i in range(len(y))
            if i not in train
        ]
    )


    return train,test



# ==========================
# Evaluate
# ==========================

def evaluate(
    X,
    n
):

    train,test=fewshot_split(
        y,
        n
    )


    model=SVC(
        kernel="rbf",
        C=1,
        gamma="scale"
    )


    model.fit(
        X[train],
        y[train]
    )


    pred=model.predict(
        X[test]
    )


    return (
        f1_score(
            y[test],
            pred,
            average="macro"
        ),
        balanced_accuracy_score(
            y[test],
            pred
        )
    )



# ==========================
# Run
# ==========================

samples=[
    10,
    25,
    50,
    100
]


X_hybrid=np.concatenate(
    [
        X_classical,
        X_quantum
    ],
    axis=1
)


print(
    "Hybrid:",
    X_hybrid.shape
)


for n in samples:


    print("================")
    print(
        "Samples/class:",
        n
    )


    f1,acc=evaluate(
        X_classical,
        n
    )


    print(
        "Classical"
    )

    print(
        "F1:",
        f1,
        "ACC:",
        acc
    )


    f1,acc=evaluate(
        X_quantum,
        n
    )


    print(
        "Quantum expanded"
    )

    print(
        "F1:",
        f1,
        "ACC:",
        acc
    )


    f1,acc=evaluate(
        X_hybrid,
        n
    )


    print(
        "Hybrid expanded"
    )

    print(
        "F1:",
        f1,
        "ACC:",
        acc
    )

