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
    "processed/qcnn_quantum_features.npz"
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
    "Quantum:",
    X_quantum.shape
)



# ==========================
# Few shot sampler
# ==========================

def fewshot_split(
    X,
    y,
    n_per_class
):

    train_idx=[]

    np.random.seed(42)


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



# ==========================
# Evaluation
# ==========================

def evaluate(
    X,
    y,
    name,
    n
):


    train_idx,test_idx = fewshot_split(
        X,
        y,
        n
    )


    model=SVC(
        kernel="rbf",
        C=1,
        gamma="scale"
    )


    model.fit(
        X[train_idx],
        y[train_idx]
    )


    pred=model.predict(
        X[test_idx]
    )


    f1=f1_score(
        y[test_idx],
        pred,
        average="macro"
    )


    acc=balanced_accuracy_score(
        y[test_idx],
        pred
    )


    return f1,acc



# ==========================
# Run benchmark
# ==========================

fewshots=[
    10,
    25,
    50,
    100
]


for n in fewshots:


    print("================")
    print(
        "Samples/class:",
        n
    )


    # classical

    f1,acc=evaluate(
        X_classical,
        y,
        "Classical",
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


    # quantum

    f1,acc=evaluate(
        X_quantum,
        y,
        "Quantum",
        n
    )


    print(
        "QCNN"
    )

    print(
        "F1:",
        f1,
        "ACC:",
        acc
    )


    # hybrid

    X_hybrid=np.concatenate(
        [
            X_classical,
            X_quantum
        ],
        axis=1
    )


    f1,acc=evaluate(
        X_hybrid,
        y,
        "Hybrid",
        n
    )


    print(
        "Hybrid"
    )

    print(
        "F1:",
        f1,
        "ACC:",
        acc
    )
