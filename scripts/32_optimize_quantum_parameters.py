import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler

from scipy.optimize import minimize

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import f1_score



# ======================
# Data
# ======================

CLASSICAL_PATH = (
    "processed/spatial_quantum_features.npz"
)

QUANTUM_INPUT_PATH = (
    "processed/quantum_input_4d.npz"
)



# ======================
# Quantum circuit
# ======================

INPUT_STATES = [
    "|1,1,0,0>",
    "|1,0,1,0>",
    "|1,0,0,1>"
]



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


    circuit=build_circuit(
        x,
        theta
    )


    for state in INPUT_STATES:


        processor=pcvl.Processor(
            "SLOS",
            circuit
        )


        processor.with_input(
            pcvl.BasicState(state)
        )


        sampler=Sampler(
            processor
        )


        probs=sampler.probs()["results"]


        for s in sorted(
            probs,
            key=str
        ):

            features.append(
                probs[s]
            )


    return features



# ======================
# Generate quantum data
# ======================


def create_quantum_features(X,theta):

    result=[]

    for i,x in enumerate(X):

        result.append(
            quantum_feature(
                x,
                theta
            )
        )


    return np.array(result)



# ======================
# Objective
# ======================


def objective(theta):


    print(
        "\nTheta:",
        theta
    )


    Q=create_quantum_features(
        X_quantum,
        theta
    )


    X_hybrid=np.concatenate(
        [
            X_classical,
            Q
        ],
        axis=1
    )


    clf=LogisticRegression(
        max_iter=500
    )


    clf.fit(
        X_hybrid,
        y
    )


    pred=clf.predict(
        X_hybrid
    )


    score=f1_score(
        y,
        pred,
        average="macro"
    )


    loss=1-score


    print(
        "F1:",
        score
    )


    return loss



# ======================
# Main
# ======================


classical=np.load(
    CLASSICAL_PATH
)

quantum=np.load(
    QUANTUM_INPUT_PATH
)


X_classical=classical["X"]

X_quantum=quantum["X"]

y=quantum["y"]



# lấy 300 mẫu

idx=[]

for c in [0,1,2]:

    ids=np.where(
        y==c
    )[0]


    idx.extend(
        np.random.choice(
            ids,
            100,
            replace=False
        )
    )



idx=np.array(idx)


X_classical=X_classical[idx]

X_quantum=X_quantum[idx]

y=y[idx]


print(
    "Dataset:",
    X_quantum.shape
)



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
        "maxiter":20
    }
)



print("================")
print("Optimized theta")

print(
    result.x
)

print(
    "Final loss:",
    result.fun
)
