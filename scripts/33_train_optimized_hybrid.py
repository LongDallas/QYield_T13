import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler

from scipy.optimize import minimize

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    classification_report
)


CLASSICAL_PATH = (
    "processed/spatial_quantum_features.npz"
)

QUANTUM_PATH = (
    "processed/quantum_input_4d.npz"
)



INPUT_STATES = [
    "|1,1,0,0>",
    "|1,0,1,0>",
    "|1,0,0,1>"
]


# =========================
# Quantum circuit
# =========================

def build_circuit(x, theta):

    circuit = pcvl.Circuit(4)


    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(x[i])
            )
        )


    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i])
            )
        )


    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



def quantum_feature(x, theta):

    features=[]


    circuit = build_circuit(
        x,
        theta
    )


    for state in INPUT_STATES:


        processor = pcvl.Processor(
            "SLOS",
            circuit
        )


        processor.with_input(
            pcvl.BasicState(state)
        )


        sampler = Sampler(
            processor
        )


        probs = sampler.probs()["results"]


        for s in sorted(
            probs,
            key=str
        ):

            features.append(
                probs[s]
            )


    return features



def extract_quantum(X, theta):

    result=[]


    for i,x in enumerate(X):

        result.append(
            quantum_feature(
                x,
                theta
            )
        )


        if (i+1)%100==0:
            print(
                "Quantum:",
                i+1
            )


    return np.array(result)



# =========================
# Load data
# =========================

classical=np.load(
    CLASSICAL_PATH
)

quantum=np.load(
    QUANTUM_PATH
)


Xc=classical["X"]

Xq=quantum["X"]

y=quantum["y"]



# =========================
# Split
# =========================

Xc_train,Xc_test,Xq_train,Xq_test,y_train,y_test = train_test_split(
    Xc,
    Xq,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


print(
    "Train:",
    Xq_train.shape
)

print(
    "Test:",
    Xq_test.shape
)



# =========================
# Optimization dataset
# =========================

def objective(theta):


    print(
        "\nTheta:",
        theta
    )


    Q = extract_quantum(
        Xq_train[:300],
        theta
    )


    Xhybrid=np.concatenate(
        [
            Xc_train[:300],
            Q
        ],
        axis=1
    )


    clf=LogisticRegression(
        max_iter=500
    )


    clf.fit(
        Xhybrid,
        y_train[:300]
    )


    pred=clf.predict(
        Xhybrid
    )


    score=f1_score(
        y_train[:300],
        pred,
        average="macro"
    )


    print(
        "F1:",
        score
    )


    return 1-score



theta0=np.array(
    [
        0.1,
        0.2,
        0.3,
        0.4
    ]
)


result=minimize(
    objective,
    theta0,
    method="COBYLA",
    options={
        "maxiter":15
    }
)



theta_star=result.x


print("================")
print(
    "Optimized theta:"
)

print(theta_star)



# =========================
# Final extraction
# =========================

Q_train=extract_quantum(
    Xq_train,
    theta_star
)

Q_test=extract_quantum(
    Xq_test,
    theta_star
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
print(
    "FINAL TEST RESULT"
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
