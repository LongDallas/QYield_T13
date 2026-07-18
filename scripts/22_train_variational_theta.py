import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler

from scipy.optimize import minimize

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score



INPUT_PATH = (
    "processed/quantum_input_features.npz"
)



# =========================
# Quantum layer
# =========================

def quantum_feature(x, theta):

    circuit = pcvl.Circuit(2)


    # Interference

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    # Data encoding

    circuit.add(
        0,
        pcvl.PS(
            phi=float(x[0])
        )
    )

    circuit.add(
        1,
        pcvl.PS(
            phi=float(x[1])
        )
    )


    # Trainable theta

    circuit.add(
        0,
        pcvl.PS(
            phi=float(theta[0])
        )
    )

    circuit.add(
        1,
        pcvl.PS(
            phi=float(theta[1])
        )
    )


    # Output interference

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState("|1,0>")
    )


    sampler = Sampler(
        processor
    )


    probs = sampler.probs()["results"]


    return np.array(
        [
            probs.get(
                pcvl.BasicState("|0,1>"),
                0
            ),

            probs.get(
                pcvl.BasicState("|1,0>"),
                0
            )
        ]
    )



# =========================
# Generate quantum dataset
# =========================

def create_quantum_features(X, theta):

    features=[]

    for x in X:

        features.append(
            quantum_feature(
                x,
                theta
            )
        )

    return np.array(features)



# =========================
# Loss function
# =========================

def objective(theta):

    print(
        "\nTesting theta:",
        theta
    )


    Xq=create_quantum_features(
        X_train,
        theta
    )


    clf=LogisticRegression(
        max_iter=300
    )


    clf.fit(
        Xq,
        y_train
    )


    pred=clf.predict(
        Xq
    )


    acc=accuracy_score(
        y_train,
        pred
    )


    loss=1-acc


    print(
        "Accuracy:",
        acc,
        "Loss:",
        loss
    )


    return loss



# =========================
# Main
# =========================

data=np.load(
    INPUT_PATH
)


X=data["X"]
y=data["y"]


# dùng 300 mẫu balanced

indices=[]


for c in [0,1,2]:

    idx=np.where(y==c)[0]

    chosen=np.random.choice(
        idx,
        100,
        replace=False
    )

    indices.extend(chosen)



indices=np.array(indices)

np.random.shuffle(indices)


X_train=X[indices]
y_train=y[indices]


print(
    "Dataset:",
    X_train.shape
)


initial_theta=np.array(
    [
        0.1,
        0.2
    ]
)


result=minimize(
    objective,
    initial_theta,
    method="Nelder-Mead",
    options={
        "maxiter":15
    }
)


print("\n================")
print("Final theta:")
print(result.x)

print(
    "Final loss:",
    result.fun
)

