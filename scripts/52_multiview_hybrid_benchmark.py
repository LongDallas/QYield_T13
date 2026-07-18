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
    "processed/multiview_quantum_features.npz"
)



# =====================================
# Load data
# =====================================

classical = np.load(
    CLASSICAL_PATH
)

quantum = np.load(
    QUANTUM_PATH
)


X_classical = classical["X"]

X_quantum = quantum["X"]

y = classical["y"]



print(
    "Classical:",
    X_classical.shape
)


print(
    "Quantum:",
    X_quantum.shape
)



# =====================================
# Few-shot split
# =====================================

def fewshot_split(
        y,
        n_per_class
):

    np.random.seed(42)

    train_idx=[]


    for c in [0,1,2]:

        idx=np.where(
            y==c
        )[0]


        selected=np.random.choice(
            idx,
            n_per_class,
            replace=False
        )


        train_idx.extend(
            selected
        )


    train_idx=np.array(
        train_idx
    )


    test_idx=np.array(
        [
            i for i in range(len(y))
            if i not in train_idx
        ]
    )


    return (
        train_idx,
        test_idx
    )



# =====================================
# Evaluation
# =====================================

def evaluate(
        X,
        y,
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


    f1=f1_score(
        y[test],
        pred,
        average="macro"
    )


    acc=balanced_accuracy_score(
        y[test],
        pred
    )


    return f1,acc



# =====================================
# Build hybrid
# =====================================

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



# =====================================
# Benchmark
# =====================================

samples=[
    10,
    25,
    50,
    100
]


for n in samples:


    print("================")
    print(
        "Samples/class:",
        n
    )


    # Classical

    f1,acc=evaluate(
        X_classical,
        y,
        n
    )


    print(
        "Classical"
    )

    print(
        "F1:",
        f1
    )

    print(
        "ACC:",
        acc
    )



    # Quantum

    f1,acc=evaluate(
        X_quantum,
        y,
        n
    )


    print(
        "Quantum multi-view"
    )

    print(
        "F1:",
        f1
    )

    print(
        "ACC:",
        acc
    )



    # Hybrid

    f1,acc=evaluate(
        X_hybrid,
        y,
        n
    )


    print(
        "Hybrid multi-view"
    )

    print(
        "F1:",
        f1
    )

    print(
        "ACC:",
        acc
    )
